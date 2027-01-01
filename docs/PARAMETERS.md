# Configuration Parameters

These are the parameters accepted for this script. From `v1.0.0`, only PostgreSQL and `TZ` must still be configured via environment variables. All other configuration values are managed through the browser Setup Wizard and stored in the database. For compatibility with older installations, environment variables are imported into the database automatically on first startup. The Setup Wizard is the landing page on a clean installation and is also available later from the menu under Administration > Setup Wizard.

How to find jellyfin **userid**:
* Log into Jellyfin from your browser as an admin
* Go to Dashboard > “admin panel” > Users.
* Click on the user’s name that you are interested
* The User ID is visible in the URL (is the part just after = ):
  * http://your-jellyfin-server/web/index.html#!/useredit.html?userId=xxxxx

How to create an the **jellyfin's API token**:
* The API Token, still as admin you can go to Dashboard > “Admin panel” > API Key and create a new one.

How to find the Plex **auth token** (X-Plex-Token):
* Sign in to the Plex Web App in your browser
* Open the browser developer tools (F12) and go to the Network tab
* Refresh a library (or any action that calls your server)
* Click a request pointing to your server, for example one ending in `/library/sections`
* Copy the `X-Plex-Token` value from the request headers or the query string
* Reference: https://plexapi.dev/authentication


The **mandatory** parameter that you need to change from the example are this:

| Parameter            | Description                                                             | Default Value                     |
|----------------------|-------------------------------------------------------------------------|-----------------------------------|
| **Mediaserver General**                        |                                                                 |                 |
| `MEDIASERVER_TYPE`   | (Required) Which media server to use: `jellyfin`, `navidrome`, `emby`, `lyrion` or `plex`. | `jellyfin` |
| `NAVIDROME_URL`      | (Required) Your Navidrome / OpenSubsonic server's full URL              | `http://YOUR_NAVIDROME_IP:4533`   |
| `NAVIDROME_USER`     | (Required for password auth) Navidrome / OpenSubsonic username.         | *(N/A - from Secret)* |
| `NAVIDROME_PASSWORD` | (Required for password auth) Navidrome / OpenSubsonic password.         | *(N/A - from Secret)* |
| `NAVIDROME_API_KEY`  | (Required for API key auth) OpenSubsonic API key. Mutually exclusive with user/password. | *(N/A - from Secret)* |
| `JELLYFIN_URL`       | (Required) Your Jellyfin server's full URL                              | `http://YOUR_JELLYFIN_IP:8096`    |
| `JELLYFIN_USER_ID`   | (Required) Jellyfin User ID.                                            | *(N/A - from Secret)* |
| `JELLYFIN_TOKEN`     | (Required) Jellyfin API Token.                                          | *(N/A - from Secret)* |
| `EMBY_URL`           | (Required) Your Emby server's full URL                                  | `http://YOUR_EMBY_IP:8096`    |
| `EMBY_USER_ID`       | (Required) Emby User ID.                                                | *(N/A - from Secret)* |
| `EMBY_TOKEN`         | (Required) Emby API Token.                                              | *(N/A - from Secret)* |
| `LYRION_URL`         | (Required) Your Lyrion server's full URL                                | `http://YOUR_LYRION_IP:9000`      |
| `PLEX_URL`           | (Required) Your Plex Media Server's full URL                            | `http://YOUR_PLEX_IP:32400`       |
| `PLEX_TOKEN`         | (Required) Plex API token (X-Plex-Token).                               | *(N/A - from Secret)* |
| `POSTGRES_USER`      | (Required) PostgreSQL username.                                         | *(N/A - from Secret)* |
| `POSTGRES_PASSWORD`  | (Required) PostgreSQL password.                                         | *(N/A - from Secret)* |
| `POSTGRES_DB`        | (Required) PostgreSQL database name.                                    | *(N/A - from Secret)* |
| `POSTGRES_HOST`      | (Required) PostgreSQL host.                                             | `postgres-service.playlist`       |
| `POSTGRES_PORT`      | (Required) PostgreSQL port.                                             | `5432`                            |
| `GEMINI_API_KEY`     | (Required if `AI_MODEL_PROVIDER` is GEMINI) Your Google Gemini API Key. | *(N/A - from Secret)* |
| `MISTRAL_API_KEY`    | (Required if `AI_MODEL_PROVIDER` is MISTRAL) Your Mistral API Key.      | *(N/A - from Secret)* |
| `OPENAI_API_KEY`     | (Required if `AI_MODEL_PROVIDER` is OPENAI) Your OpenAI / OpenRouter API Key. Leave the default when pointing at a local Ollama instance. | `no-key-needed` |
| **AudioMuse-AI Authentication**                        |                                                                 |                 |
| `AUTH_ENABLED`     | Enable the AudioMuse-AI authentication layer | `true`|
| `AUDIOMUSE_USER`    | Username for web UI login     | *(N/A - from Secret)* |
| `AUDIOMUSE_PASSWORD`     | Password for web UI login   | *(N/A - from Secret)* |
| `API_TOKEN`     | Bearer token for API/worker requests | *(N/A - from Secret)* |
| `JWT_SECRET`     | HMAC key used to sign session JWTs | *from Secret OR automatically created if blank* |
| `OIDC_ENABLED`     | Show a single sign-on button that logs in through an OpenID Connect provider (only with `AUTH_ENABLED`). Disabling SSO clears the saved provider configuration. See [AUTH](AUTH.md) | `false` |
| `OIDC_ISSUER_URL`     | Issuer URL of the provider. You can also paste its full OpenID Configuration URL (`/.well-known/openid-configuration`). | `""` |
| `OIDC_CLIENT_ID`     | Client ID registered at the provider | `""` |
| `OIDC_CLIENT_SECRET`     | Client secret; blank for a public client | `""` |
| `OIDC_SCOPES`     | Space-separated scopes asked at login (`openid` is always added) | `openid profile email` |
| `OIDC_USERNAME_CLAIM`     | Claim that becomes the AudioMuse-AI username | `preferred_username` |
| `OIDC_GROUPS_CLAIM`     | Claim that lists the user's groups. Required for SSO group access checks | `groups` |
| `OIDC_USER_GROUP`     | Required provider group whose members can sign in as normal users | `audiomuseai-users` |
| `OIDC_ADMIN_GROUP`     | Required provider group whose members can sign in as admins; users outside both groups are denied | `audiomuseai-admin` |
| `OIDC_BUTTON_LABEL`     | Text of the single sign-on button on the login page | `Sign in with SSO` |
| `OIDC_REDIRECT_URI`     | Callback URL to register at the provider; required when SSO is enabled and sent verbatim as `redirect_uri` | `""` |
| `OIDC_CA_CERT`     | PEM certificate of an `https://` provider with a self-signed or private-CA certificate; a hostname mismatch is allowed only if the server presents the exact single pasted certificate. CA-issued certificates and bundles require a matching endpoint name | `""` |
| `OIDC_VERIFY_TLS`     | Check the provider's HTTPS certificate. `false` accepts any certificate: last resort only, see [AUTH](AUTH.md#login-with-single-sign-on-oidc) | `true` |
| `OIDC_HTTP_CONNECT_TIMEOUT`     | Connect timeout in seconds for provider discovery, token, JWKS and userinfo calls. Failed connect attempts are retried twice before reporting a timeout. Raise it for a slow or lossy self-hosted network | `10` |
| `OIDC_HTTP_READ_TIMEOUT`     | Read timeout in seconds for provider discovery, token, JWKS and userinfo calls. Raise it if a self-hosted provider answers slowly | `30` |


These parameters can be left as-is:

| Parameter               | Description                                  | Default Value     |
|-------------------------|----------------------------------------------|-------------------|
| `CLEANING_SAFETY_LIMIT` | Max distinct albums whose stale server mappings can be removed in one manual or scheduled cleaning run, across all servers. The same limit caps orphaned album deletion when enabled. A value of `0` disables both removals. | `100`             |
| `CLEANING_CATALOGUE`    | Enables deletion of orphaned catalogue tracks during scheduled cleaning and sets the initial value of the manual cleaning checkbox. Manual runs can override it for a single run. | `false` |
| `MUSIC_LIBRARIES`       | Comma-separated list of music libraries/folders for analysis. If empty, all libraries/folders are scanned. For Lyrion: Use folder paths like "/music/myfolder". For Navidrome/Jellyfin: Use library/folder names. | `""` (empty - scan all) |
| `ENABLE_PROXY_FIX` | Enable Proxy Fix for Flask when behind a reverse proxy. Example Nginx configuration: [config.py](https://github.com/NeptuneHub/AudioMuse-AI/blob/main/config.py#L918) | `false` |
| `DASHBOARD_BROWSE_PAGE_SIZE` | Rows per page in the Song/Artist/Album browse view opened from the dashboard.                | `100` |
| `DASHBOARD_BROWSE_MAX_OFFSET` | Deepest OFFSET a browse query may reach. Past this the API stops paging and asks you to refine with search/filters, so a 1M-row catalogue cannot be hit with a pathological deep-page scan. | `50000` |
| `TASK_HISTORY_MAX_ROWS_PER_TYPE` | Most finished tasks the history keeps for each task type, so a task that runs every minute (for example a plugin's) cannot push out the last analysis or clustering run. | `100` |
| `TZ`     | Set the time zone of all containers (Flask, worker and PostgreSQL) | `UTC` |

These are the default parameters used when launching analysis or clustering tasks. You can change them directly in the front-end.

| Parameter                                   | Description                                                                                                                | Default Value   |
|---------------------------------------------|----------------------------------------------------------------------------------------------------------------------------|-----------------|
| **CLAP - TEXT SEARCH AND MUSICNN MODEL**    |                                                                                                                            |                 |
| `CLAP_ENABLED`                              | If false disable CLAP model during the analysis and the use of Text Search functionality.                                  | `true` |
| `CLAP_PYTHON_MULTITHREADS`                  | CPU threading for CLAP analysis. False (default) = Use ONNX internal threading (recommended). True = Use Python ThreadPoolExecutor  | `false`         |
| `PER_SONG_MODEL_RELOAD`                     | Model reloading strategy. true (default) = Unload MusiCNN and CLAP after each song (stable VRAM, slower). false = MusiCNN reloads every 20 songs, CLAP at album end (faster but may accumulate VRAM) | `true`          |
| `MUSICNN_BATCH_SIZE`                        | Max spectrogram patches per MusiCNN embedding inference call. Small batches keep peak RAM/VRAM flat on long tracks. 0 = whole track in one batch (previous behavior) | `8`             |
| **Analysis General**                        |                                                                                                                            |                 |
| `NUM_RECENT_ALBUMS`                         | Number of recent albums to scan (0 for all).                                                                              | `0`             |
| `TOP_N_MOODS`                               | Number of top moods per track for feature vector.                                                                         | `5`             |
| `ANALYSIS_MONITOR_DB_INTERVAL`              | Min seconds between DB child-status reconciliations in the analysis monitor (0 = every poll; active jobs still drain via the queue on every poll). | `10` |
| `ANALYSIS_STALL_TIMEOUT_MINUTES`            | Last-resort safety valve for analysis, the twin of `CLUSTERING_STALL_TIMEOUT_MINUTES`: minutes during which no album finished, none failed, and no running album advanced even one track, before the parent gives up on the albums it is waiting for and finishes. They are counted as failed albums in the run summary. The window restarts at every sign of life, so a merely slow album never trips it. `0` = never give up. | `60` |
| `ANALYSIS_MAX_STALL_GIVE_UPS`               | How many times one analysis run may give up on a wedged album before it stops dispatching new albums and finishes with what it has analysed. The analysis counterpart of `CLUSTERING_EARLY_STOP_BATCHES`: without it a worker that wedges on every album it claims makes the run last one `ANALYSIS_STALL_TIMEOUT_MINUTES` window per album, forever. `0` = no bound. | `3` |
| `INDEX_BUILD_WORKERS`                       | Worker processes for the CPU-bound parts of a similarity index rebuild (the per-artist GMM fits). `0` = auto (half the cores, capped at 8); `1` = fit in-process. | `0` |
| `CATALOGUE_ID_SCHEME_VERSION`               | Version of the `fp_<n>` content-id scheme. New ids are minted at this version and the startup migration relabels every older-version id up to it exactly once. Bump it only to force a one-time catalogue re-migration. | `4` |
| `CHROMAPRINT_COLLECTION_ENABLED`            | Compute and store a Chromaprint acoustic fingerprint per analyzed track (needs the fpcalc binary; off if it is missing).    | `true`          |
| `CHROMAPRINT_GATE_ENABLED`                  | Use stored fingerprints as an extra same-recording check in duplicate detection; skipped for any pair missing a print.      | `true`          |
| `CHROMAPRINT_MATCH_THRESHOLD`               | Fraction of matching fingerprint bits at/above which two tracks are the same recording. Higher = split more aggressively.   | `0.95`          |
| **Clustering General**                      |                                                                                                                            |                 |
| `ENABLE_CLUSTERING_EMBEDDINGS`              | Whether to use audio embeddings (True) or score-based features (False) for clustering.                                    | `true`          |
| `CLUSTER_ALGORITHM`                         | Default clustering: `kmeans`, `dbscan`, `gmm`, `spectral`.                                                                | `kmeans`        |
| `MAX_SONGS_PER_CLUSTER`                     | Max songs per generated playlist segment.                                                                                 | `0`             |
| `MAX_SONGS_PER_ARTIST`                      | Max songs from one artist per cluster, and in Search by Song results (Search by Recording page).                            | `3`             |
| `MAX_DISTANCE`                              | Normalized distance threshold for tracks in a cluster.                                                                    | `0.5`           |
| `CLUSTERING_RUNS`                           | Iterations for Monte Carlo evolutionary search.                                                                           | `1000`          |
| `TOP_N_CLUSTERING_PLAYLIST`                 | Exact final playlist cap. With the default 10, select two centroid-distant playlists for each of the three most represented genres, then four centroid-distant playlists with distinct non-top genres. | `10`            |
| `MIN_PLAYLIST_SIZE_FOR_TOP_N`               | Min songs a playlist must have to be considered in the first pass of the Top-N selection.                                 | `20`            |
| `CLUSTERING_CLEANING`                       | When true, existing `_automatic` playlists are deleted before the new clusters are created. Set false to preserve old automatic playlists when running clustering. | `true`          |
| `USE_GPU_CLUSTERING`                        | When true enable the use of GPU on K-Means, DBSCAN, PCA and Spectral                                                                | `false`         |
| `CLUSTERING_AUTO_CALIBRATION`               | Automatic parameter discovery: per server, quick probe runs tune cluster count/eps and sampling percentile before the real run. False = always use the configured defaults as-is. | `true`          |
| `CLUSTERING_MAX_PLAYLIST_SONGS`             | Auto-calibration soft target: try to keep generated playlists at or under this many songs (big still beats empty).        | `200`           |
| `CLUSTERING_CALIBRATION_MAX_TRIES`          | Auto-calibration probe runs per server before the real clustering starts.                                                 | `3`             |
| `CLUSTERING_SUBSET_SONGS`                   | Exact number of songs sampled per clustering iteration: stratified by genre, topped up with random songs. Smaller only when the library has fewer songs. | `10000`         |
| `CLUSTERING_EARLY_STOP_BATCHES`             | Finish clustering early after this many consecutive batches that brought back nothing better, keeping the best result found so far (running batches still complete; no new ones are enqueued). A batch that crashed counts as one of them, so this is also how many batch failures end a run: after this many crashes the clustering stops and returns its best result instead of continuing. | `3`             |
| `CLUSTERING_STALL_TIMEOUT_MINUTES`          | Last-resort safety valve: minutes during which NOTHING anywhere in a clustering run changed (no batch finished, failed, launched or disappeared, and no running batch advanced even one iteration) before the parent ends the batches a worker is holding and launches the next one. The window restarts at every sign of life, so it is not a per-batch budget: a merely slow batch, or one a fresh worker picked up after the previous worker died, never trips it. `0` = never give up. | `60` |
| `CLUSTERING_MAX_STALL_GIVE_UPS`             | How many times one clustering run may give up on a wedged batch before it stops launching new ones and finishes with its best result. The clustering twin of `ANALYSIS_MAX_STALL_GIVE_UPS`. This used to be fixed at 1, so the first wedged batch ended the whole search and an overnight run of fifty batches could return the result of five. A given-up batch is also counted as failed, so `CLUSTERING_EARLY_STOP_BATCHES` and `CLUSTERING_MAX_FAILED_BATCHES` still end a run whose batches are genuinely all dying. `0` = no bound. | `3` |
| `CLUSTER_NAMING_AI_HISTORY`                 | When true, AI playlist naming also avoids names used in previous clustering runs (name history and existing playlists). False only avoids duplicates within the current run. | `false`         |
| `PLAYLIST_NAME_HISTORY_ROUNDS`              | How many previous clustering rounds (per server) of playlist names AI naming avoids when `CLUSTER_NAMING_AI_HISTORY` is on. | `2`             |
| **Cron Scheduler Retry**                    |                                                                                                                           |                 |
| `CRON_RETRY_MAX_MINUTES`                    | Max minutes a scheduled run that was blocked by a running queue-guard task (analysis, clustering, cleaning, provider migration or any plugin task) waits in the retry list before it is recorded as skipped and not run. | `240`           |
| `CRON_RETRY_INTERVAL_MINUTES`               | How often the cron manager re-attempts blocked scheduled runs while they are inside the retry window. Clamped to stay below `CRON_RETRY_MAX_MINUTES` so a misconfiguration cannot disable retries. | `10`            |
| **Instant Playlist General**                |                                                                                                                           |                 |
| `INSTANT_PLAYLIST_DEFAULT_N_RESULTS`        | Number of songs the instant playlist aims for when the caller sends no count. It is both the value the chat page's "Number of songs" box starts on and the fallback for a direct API call. | `50`            |
| `INSTANT_PLAYLIST_MAX_N_RESULTS`            | Maximum the chat page's "Number of songs" box accepts. Frontend-only: the `/chat/api/chatPlaylist` API enforces no upper bound, so an API caller can ask for more. | `200`           |
| `INSTANT_PLAYLIST_MAX_INPUT_CHARS`          | Longest chat request (in characters) the instant playlist accepts. Enforced by both `/chat/api/chatPlaylist` endpoints (longer requests get a 400) and used as the chat page textarea's limit. | `2000`          |
| `MAX_SONGS_PER_ARTIST_PLAYLIST`             | Max songs from a single artist in the instant playlist (diversity enforcement).                                           | `5`             |
| `PLAYLIST_ENERGY_ARC`                       | Enable energy-arc shaping for playlist ordering (gentle start -> peak -> cool down).                                       | `false`         |
| **Similarity General**                      |                                                                                                                           |                 |
| `IVF_METRIC`                                | Distance metric used by the similarity index: `angular` (cosine), `euclidean`, or `dot` (inner product). Changing it requires an index rebuild.                                                                                            | `angular`       |
| **Disk-Paged IVF Similarity Index**         |                                                                                                                            |                 |
| `IVF_NPROBE`                                | Number of nearest IVF cells probed per query - the dominant recall/latency knob. Higher = better recall + slower queries.   | `1024`          |
| `IVF_RERANK_OVERFETCH`                      | int8 is the coarse stage: the similarity query over-fetches this multiple of the result pool and re-ranks it with exact float32 (read from the source `embedding` table) so the top-K ordering matches full precision. Higher = more exact tail recall, more per-query float32 reads. | `4`             |
| `IVF_NLIST_MAX`                             | Upper cap on the number of IVF cells (coarse centroids) created at build time. Requires an index rebuild after change.      | `8192`          |
| `IVF_STORAGE_DTYPE`                         | Stored cell-vector precision: `i8` (int8; angular only, euclidean/dot fall back to f16), `f16`, or `f32` (no quantization). Smaller = less RAM and disk I/O; distances are computed directly in that dtype via NumKong (NumPy fallback). Requires an index rebuild after change. | `i8`            |
| `IVF_TRAIN_POINTS_PER_CELL`                 | Target training vectors per cell; the training sample is this × nlist, capped at the library size (FAISS floor ~39). Requires an index rebuild after change. | `50`            |
| `IVF_MAX_CELL_MB`                           | Oversized cells are split at build time so no single stored cell exceeds this many MB. Requires an index rebuild after change. | `12`            |
| `IVF_MAX_PART_SIZE_MB`                      | Hard cap (MB) on every stored BYTEA value (cells and directory parts) in Postgres. Requires an index rebuild after change.  | `50`            |
| `IVF_QUERY_CACHE_MB`                        | Hard cap (MB) on the per-request decoded-vector cache.                                                                      | `128`           |
| `IVF_READ_BATCH_CELLS`                      | Number of cells fetched per database round-trip during a query.                                                            | `16`            |
| `IVF_GLOBAL_CACHE_MB`                       | Hard cap (MB) on the process-wide, cross-request decoded-cell cache shared by all indexes. `0` disables it.                 | `1024`          |
| `IVF_PRELOAD_ALL`                           | When `true`, stream every cell into the global cache at load time (fully in-memory IVF), still bounded by `IVF_GLOBAL_CACHE_MB`. | `false`         |
| `IVF_GLOBAL_CACHE_IDLE_SECONDS`             | Drop the whole global cell cache after this many seconds with no access (frees idle RAM). `0` = never drop.                 | `300`           |
| `IVF_RESULT_CACHE_SECONDS`                  | TTL (seconds) for cached similar-song / max-distance results so repeated identical queries are instant. `0` disables it.    | `300`           |
| `IVF_RESULT_CACHE_MAX`                      | Maximum number of distinct cached query results per result cache.                                                          | `2048`          |
| `IVF_MAX_DISTANCE_NPROBE`                   | Farthest cells probed when computing the max-distance display value (reverse-IVF). `0` or a value ≥ nlist forces an exact full scan. | `256`           |
| `IVF_DISK_CACHE_ENABLED`                    | When `true`, export each index's cells to a local file at load and serve queries via mmap (OS page cache) instead of reading from Postgres per query. `false` = read from Postgres. | `true`          |
| `IVF_DISK_CACHE_IDLE_SECONDS`               | Drop the resident (RSS) pages of every disk-cache mmap after this many seconds with no query (mapping stays; the next query re-faults from disk). Frees idle RAM. `0` = never drop. | `300`           |
| `IVF_LAZY_LOAD_RETRY_SECONDS`               | Only the Flask process loads the indexes at startup; a worker task that queries one loads it on first query. Minimum seconds between retries when that load finds no index in the database, so a library with no analysis yet is not re-queried on every call. | `60` |
| `SIMILARITY_ELIMINATE_DUPLICATES_DEFAULT`   | It enable the possibility of use the `MAX_SONGS_PER_ARTIST` also in similar song                                          | `true`          |
| `SIMILARITY_RADIUS_DEFAULT`                 | Default behavior for radius similarity mode. When `true`, similarity results may be re-ordered using the radius (bucketed) algorithm for better listening paths. | `true`          |
| `INSTRUMENTAL_FILTER_DEFAULT`               | Where the Instrumental switch starts on every page, and the mode of the scheduled Sonic Fingerprint: `mixed`, `instrumental_only` (Only) or `vocals_only` (Exclude). Mixed is used, and the setting is locked in the wizard, while CLAP or lyrics analysis is off. API calls without `vocal_mode` stay Mixed, and each radio keeps its own mode. Edited in Setup -> Advanced -> Similarity & IVF Index. | `mixed`         |
| **Sonic Fingerprint General**               |                                                                                                                            |                 |
| `SONIC_FINGERPRINT_TOP_N_SONGS`             | Number of most-played/most-recent tracks used as the fingerprint seed pool.                                               | `20`            |
| `SONIC_FINGERPRINT_NEIGHBORS`               | Default number of track for the sonic fingerprint                                                                         | `50`            |
| `SONIC_FINGERPRINT_MAX_SONGS_PER_ALBUM`     | **Navidrome only.** Max tracks a single album may contribute to the fingerprint seed pool, so one large album (e.g. a 100+ track DJ mix) cannot dominate. Other media servers fetch top songs directly and ignore this. | `3`             |
| `SONIC_FINGERPRINT_CRON_PLAYLIST_NAME`      | Name of the playlist the scheduled (cron) sonic fingerprint run creates on the media server. The run looks for this exact name and replaces it in place, so a scheduled run updates one playlist instead of piling up new ones. | `Sonic Fingerprint by AudioMuse-AI` |
| **Album Creation General**                   |                                                                                                                            |                 |
| `ALBUM_CREATION_TRACKS`                      | Number of tracks in a created album (the CD format measured on real albums). The album is built from a song or from a few words describing it. | `12`            |
| `ALBUM_CREATION_MUSICNN_SHARE`               | Share of MusiCNN in the space a created album is measured in; the rest is DCLAP, which knows an album's instruments and voices better. `1.0` builds the album on MusiCNN alone. | `0.5`           |
| `ALBUM_CREATION_COHESION`                    | Target mean pairwise cosine between the tracks of a created album, in that mixed space. Plain similar-song sets sit at 0.92. The default is calibrated: there an album of several artists holds its instruments and voices together as tightly as a real album does. Lower is more eclectic, and 0.80 already changes genre. | `0.86`          |
| `ALBUM_CREATION_LYRIC_SHARE`                 | Share of the candidates kept by what their lyrics are about, the ones nearest the seed. A preference, not a rule: it applies while enough candidates remain and never judges a track without lyrics. `1.0` turns it off. | `0.25`          |
| `ALBUM_OF_THE_WEEK_PLAYLIST_NAME`            | Name of the playlist the scheduled (cron) Album of the Week run creates on every media server. The run looks for this exact name and replaces it in place. | `Album of the Week by AudioMuse-AI` |
| **Song Player General**                      |                                                                                                                            |                 |
| `SONG_DEMO_SECONDS`                          | Seconds of each song the song player plays when **Demo** is ticked, around its chorus or drop. Also the length `POST /api/demo` uses when the request sends none. At least `5`; a song that is not longer plays whole. Needs the neural fingerprint. | `30`            |
| **Smart Fade General**                       |                                                                                                                            |                 |
| `SMART_FADE_BEAT_MIX_ENABLED`                | Smart fade may play the beat-matched mix with a bass swap where the beats of both songs surely line up. Set with the switches of the setup wizard's **Smart Fade** panel, which need the neural fingerprint; the default crossfade has no switch and is always on. Off: a beat lock plays the percussion mix or the beat rise where they fit, else the pair is planned at its own speed like a pair without a lock (EQ blend, filter rise, vocal handoff or the default crossfade). | `true`          |
| `SMART_FADE_BEAT_RISE_ENABLED`               | Smart fade may play the beat-matched rise, where a locked next song at least 6 dB louder comes in from the treble down. Off: those pairs get the beat-matched mix. | `true`          |
| `SMART_FADE_PERCUSSION_MIX_ENABLED`          | Smart fade may play the beat-matched percussion mix where both parts are drum-led. Off: a locked drum-led pair gets the beat rise or the beat-matched mix, and a pair without a lock no percussion mix. | `true`          |
| `SMART_FADE_EQ_BLEND_ENABLED`                | Smart fade may play the EQ blend where one of the two parts has no drums. Off: those pairs try the filter rise, then the vocal handoff, then the default crossfade. | `true`          |
| `SMART_FADE_FILTER_RISE_ENABLED`             | Smart fade may play the filter rise, where a louder next song at a related tempo comes in through an opening high-pass. Off: those pairs try the vocal handoff, then the default crossfade. | `true`          |
| `SMART_FADE_VOCAL_HANDOFF_ENABLED`           | Smart fade may play the vocal handoff where the voices of both songs overlap. Off: those pairs get the default crossfade, which then never filters the voices. | `true`          |
| `SMART_FADE_END_MARGIN_SECONDS`              | Seconds of audible tail the voice check prefers to leave after the mix; the ending recovery may use some of it after its quality checks. | `2`             |
| `SMART_FADE_SEARCH_SECONDS`                  | Seconds before the planned mix in which the voice check looks for a better ending cue. | `32`            |
| `SMART_FADE_ENERGY_DROP_DB`                  | dB under a song's loud level (its 80th percentile) from which the voice check counts a moment as weak and avoids mixing over it. | `3`             |
| `SMART_FADE_RECOVER_SECONDS`                 | Seconds of song audio the voice check may win back in total through small, quality-checked cue shifts. | `4`             |
| `SMART_FADE_END_RECOVER_SECONDS`             | Further seconds the ending may move toward the requested end point, keeping a small audible tail. | `4`             |
| `SMART_FADE_ENTRY_LIMIT_SECONDS`             | Seconds after the next song's first sound within which the voice check may place its entry. | `12`            |
| `SMART_FADE_VOCAL_MIX_SECONDS`               | Longest mix, in seconds, where the voices of both songs overlap most of the time. | `14`            |
| `SMART_FADE_VOCAL_DUCK_DB`                   | dB the voice exchange moves the mids between two overlapping singers, scaled by how much they overlap (at most 9). | `6`             |
| `SMART_FADE_VOCAL_TAIL_DB`                   | Extra late cut of the ending song's mids in a vocal clash, in dB; its highs and fader use half. | `6`             |
| `SMART_FADE_LEVEL_CACHE_SIZE`                | Maximum completed measurements per in-memory Smart Fade cache. The Transition API also saves per-song measurements in PostgreSQL. `0` disables both caches. | `128`           |
| `SMART_FADE_IDLE_SECONDS`                    | Seconds after the last transition before the process that makes transitions ends and gives back its memory; the next transition starts it again (a few seconds more). | `300`           |
| `SMART_FADE_DJUSTIFY`                        | When both songs have the saved `SMART_FADE_ADVANCED` analysis, the transition is also rendered with up to two shorter mixes; one is kept only if it beats the original with no new vocal cut, vocal overlap, clipping, key clash or loudness drop. With an AI provider set, the AI may pick among equally good mixes within 350 ms; it gets only measurements, never audio or lyrics. Off: the original mix plays. | `true`          |
| **Song Alchemy General**                     |                                                                                                                            |                 |
| `ALCHEMY_DEFAULT_N_RESULTS`                  | Number of similar songs to return when creating the Alchemy result (default).                                              | `50`            |
| `ALCHEMY_MAX_N_RESULTS`                      | Maximum the Alchemy page's "Number of results" box accepts. Frontend-only: the `/api/alchemy` and radio APIs enforce no upper bound, so an API caller can ask for more. | `200`           |
| `ALCHEMY_TEMPERATURE`                        | Temperature for probabilistic sampling in Song Alchemy (softmax temperature). Use `0.0` for deterministic selection.       | `1.0`           |
| **Similar Song and Song Path Duplicate filtering General** |                                                                                                            |                 |
| `DUPLICATE_DISTANCE_THRESHOLD_COSINE`       | Less than this cosine distance the track is a duplicate.                                                                  | `0.01`          |
| `DUPLICATE_DISTANCE_THRESHOLD_EUCLIDEAN`    | Less than this euclidean distance the track is a duplicate.                                                               | `0.15`          |
| `DUPLICATE_DISTANCE_THRESHOLD_COSINE_LYRICS` | Less than this cosine distance the track is a duplicate, for the SemGrove (Lyrics Search "By Song") and the Song Path in SemGrove mode. Kept separate from the audio threshold because the SemGrove vector is mostly lyrics. | `0.05`          |
| `DUPLICATE_DISTANCE_THRESHOLD_COSINE_LYRICS_TEXT` | Less than this cosine distance the track is a duplicate, for the Lyrics Search "By Text" tab (768-dim lyrics embedding). Also collapses runs of tracks whose lyrics embedding is identical, such as instrumentals. | `0.05` |
| `DUPLICATE_DISTANCE_THRESHOLD_COSINE_LYRICS_AXIS` | Less than this cosine distance the track is a duplicate, for the Lyrics Search "By Axis" tab. `0.0` disables it, which is the default: axis distances are so tightly packed that any positive value removes a large share of genuine results. | `0.0` |
| `DUPLICATE_DISTANCE_THRESHOLD_HYPERBOLIC`   | Less than this **hyperbolic** (arccosh) distance the track is a duplicate, for Hyperbolic search by song and the Geodesic Journey. Not a cosine distance, so the value is roughly thirty times larger than the cosine ones above. | `0.30` |
| `DUPLICATE_DISTANCE_THRESHOLD_COSINE_CLAP`  | Less than this cosine distance the track is a duplicate, for CLAP text search. Use the same value as the audio filter: CLAP vectors sit closer to each other, so the app scales the limit for them. | `0.01`          |
| `DUPLICATE_DISTANCE_THRESHOLD_NEURAL_FINGERPRINT` | Less than this cosine distance between two whole-song neural fingerprints, confirmed by a 20 s alignment, the track is a duplicate, for Search by Song (Search by Recording page). Every kept song is compared, not only the last one. `0.0` disables it. | `0.25` |
| `DUPLICATE_DISTANCE_CHECK_LOOKBACK`         | How many previous song need to be checked for duplicate.                                                                  | `1`             |
| `MOOD_SIMILARITY_THRESHOLD`                 | Maximum normalized distance for mood similarity filtering. Lower value will give more importance to mood                  | `0.15`          |
| `MOOD_SIMILARITY_ENABLE`                    | Enable or disable mood similarity filtering globally.                                                                     | `false`         |
| `MOOD_SCORE_MATCH_THRESHOLD`                | A 0-1 mood / other-feature score at or above this counts as the tag applying to the track (used by playlist naming and clustering post-processing). | `0.5` |
| **Song Path General**                       |                                                                                                                            |                 |
| `PATH_DISTANCE_METRIC`                      | The distance metric to use for pathfinding. Options: 'angular', 'euclidean'                                               | `angular`       |
| `PATH_DEFAULT_LENGTH`                       | Default number of songs in the path if not specified in the API request                                                   | `25`            |
| `PATH_FIX_SIZE`                             | When `true`, path generation will attempt to produce exactly the requested path length using centroid merging and backfilling. When `false`, the algorithm will perform a single best pick per centroid and may return a shorter path. Can be overridden per-request via the `path_fix_size` query parameter. | `false`         |
| **Evolutionary Clustering & Scoring**      |                                                                                            |                                        |
| `TOP_K_MOODS_FOR_PURITY_CALCULATION`        | Number of centroid's top moods to consider when calculating playlist purity.              | `3`                                    |
| `EXPLOITATION_START_FRACTION`               | Fraction of runs before starting to use elites.                                           | `0.2`                                  |
| `EXPLOITATION_PROBABILITY_CONFIG`           | Probability of mutating an elite vs. random generation.                                   | `0.7`                                  |
| `MUTATION_INT_ABS_DELTA`                    | Max absolute change for integer parameter mutation.                                        | `3`                                    |
| `MUTATION_FLOAT_ABS_DELTA`                  | Max absolute change for float parameter mutation.                                          | `0.05`                                 |
| `MUTATION_KMEANS_COORD_FRACTION`            | Fractional change for KMeans centroid coordinates.                                        | `0.05`                                 |
| **K-Means Ranges**                          |                                                                                            |                                        |
| `NUM_CLUSTERS_MIN`                          | Min $K$ for K-Means.                                                                      | `40`                                   |
| `NUM_CLUSTERS_MAX`                          | Max $K$ for K-Means.                                                                      | `100`                                  |
| **DBSCAN Ranges**                           |                                                                                            |                                        |
| `DBSCAN_EPS_MIN`                            | Min epsilon for DBSCAN.                                                                   | `0.1`                                  |
| `DBSCAN_EPS_MAX`                            | Max epsilon for DBSCAN.                                                                   | `0.5`                                  |
| `DBSCAN_MIN_SAMPLES_MIN`                    | Min `min_samples` for DBSCAN.                                                             | `5`                                    |
| `DBSCAN_MIN_SAMPLES_MAX`                    | Max `min_samples` for DBSCAN.                                                             | `20`                                   |
| **GMM Ranges**                              |                                                                                            |                                        |
| `GMM_N_COMPONENTS_MIN`                      | Min components for GMM.                                                                   | `40`                                   |
| `GMM_N_COMPONENTS_MAX`                      | Max components for GMM.                                                                   | `100`                                  |
| `GMM_COVARIANCE_TYPE`                       | Covariance type for GMM: `diag` (default, fast on embeddings), `full`, `tied`, `spherical`. | `diag`                                 |
| **Spectral Ranges**                         |                                                                                            |                                        |
| `SPECTRAL_N_CLUSTERS_MIN`                   | Min components for Spectral clustering.                                                   | `40`                                   |
| `SPECTRAL_N_CLUSTERS_MAX`                   | Max components for Spectral clustering.                                                   | `100`                                  |
| `SPECTRAL_N_NEIGHBORS`                      | Number of Neighbors on which do clustering. Higher is better but slower                   | `20`                                   |
| **PCA Ranges**                              |                                                                                            |                                        |
| `PCA_COMPONENTS_MIN`                        | Min PCA components (0 to disable).                                                        | `0`                                    |
| `PCA_COMPONENTS_MAX`                        | Max PCA components (e.g., `8` for feature vectors, `199` for embeddings).                 | `199`                                  |
| **AI Naming (*)**                           |                                                                                            |                                        |
| `AI_MODEL_PROVIDER`                         | AI provider: `OLLAMA`, `GEMINI`, `MISTRAL`, `OpenAI` or `NONE`.                           | `NONE`                                 |
| `AI_REQUEST_TIMEOUT_SECONDS`                | Timeout (in seconds) for AI API requests. Increase for slower hardware or larger models.  | `300`                                  |
| `MAX_SONGS_IN_AI_PROMPT`                    | Max songs included in an AI naming prompt; larger playlists use only the first N songs.   | `25`                                   |
| `AI_NAMING_PROMPT_MODE`                     | Clustering playlist naming style: `concept` (the AI picks one word and AudioMuse-AI adds the genre) or `title` (the AI writes the whole title from a sample of the playlist songs). Edited in Setup -> AI Prompt. | `concept`                              |
| `AI_NAMING_TITLE_PROMPT`                    | Instructions used by the `title` naming style. Only the instructions are editable; the song sample and the last titles already used are always appended after them. Edited in Setup -> AI Prompt. | see `config.py`                        |
| `AI_TOOLCALL_TEMPERATURE`                   | Sampling temperature for the tool-calling (playlist planning) LLM request. Kept low so the same request picks the same tools every time. Qwen3-family models warn against greedy decoding, so do not set this to `0`. | `0.2`             |
| `AI_TOOLCALL_TOP_P`                         | Nucleus sampling cutoff for the tool-calling request.                                     | `0.8`                                  |
| `AI_TOOLCALL_TOP_K`                         | Top-k sampling cutoff for the tool-calling request.                                       | `20`                                   |
| `AI_TOOLCALL_MIN_P`                         | Minimum token probability for the tool-calling request.                                   | `0.0`                                  |
| `AI_TOOLCALL_NUM_PREDICT`                   | Max tokens the tool-calling request may generate.                                         | `1536`                                 |
| `AI_MAX_TOOL_CALLS`                         | Max tool calls kept from one Instant Playlist plan (bounds both the planner and the output grammar). | `4`                          |
| `TOP_N_ELITES`                              | Number of best solutions kept as elites.                                                  | `10`                                   |
| `SAMPLING_PERCENTAGE_CHANGE_PER_RUN`        | Percentage of songs to swap out in the stratified sample on every run, including the first run of a batch (0.0 to 1.0; limited when a genre has no unsampled alternatives). | `0.2`                                  |
| `MIN_SONGS_PER_GENRE_FOR_STRATIFICATION`    | Minimum number of songs to target per stratified genre during sampling.                   | `100`                                  |
| `STRATIFIED_SAMPLING_TARGET_PERCENTILE`     | Percentile of genre song counts to use for target songs per stratified genre.             | `50`                                   |
| `OLLAMA_SERVER_URL`                         | URL for your Ollama instance (if `AI_MODEL_PROVIDER` is OLLAMA).                          | `http://localhost:11434/api/generate` |
| `OLLAMA_MODEL_NAME`                         | Ollama model to use (if `AI_MODEL_PROVIDER` is OLLAMA).                                   | `qwen3.5:9b`                          |
| `GEMINI_MODEL_NAME`                         | Gemini model to use (if `AI_MODEL_PROVIDER` is GEMINI).                                   | `gemini-2.5-pro`                      |
| `MISTRAL_MODEL_NAME`                        | Mistral model to use (if `AI_MODEL_PROVIDER` is MISTRAL).                                 | `ministral-3b-latest`                  |
| `OPENAI_MODEL_NAME`                         | OpenAI or OpenRouter model to use (if `AI_MODEL_PROVIDER` is OPENAI). Falls back to `OLLAMA_MODEL_NAME` if unset. | `llama3.1:8b` |
| `OPENAI_SERVER_URL`                         | URL for OpenAI / OpenRouter (if `AI_MODEL_PROVIDER` is OPENAI). Falls back to `OLLAMA_SERVER_URL` if unset. | `http://localhost:11434/api/generate` |
| **Scoring Weights**                         |                                                                                            |                                        |
| `SCORE_WEIGHT_DIVERSITY`                    | Weight for inter-playlist mood diversity.                                                 | `2.0`                                  |
| `SCORE_WEIGHT_PURITY`                       | Weight for playlist purity (intra-playlist mood consistency).                             | `1.0`                                  |
| `SCORE_WEIGHT_OTHER_FEATURE_DIVERSITY`      | Weight for inter-playlist 'other feature' diversity.                                      | `0.0`                                  |
| `SCORE_WEIGHT_OTHER_FEATURE_PURITY`         | Weight for intra-playlist 'other feature' consistency.                                    | `0.0`                                  |
| `SCORE_WEIGHT_SILHOUETTE`                   | Weight for Silhouette Score (cluster separation).                                         | `0.0`                                  |
| `SCORE_WEIGHT_DAVIES_BOULDIN`               | Weight for Davies-Bouldin Index (cluster separation).                                     | `0.0`                                  |
| `SCORE_WEIGHT_CALINSKI_HARABASZ`            | Weight for Calinski-Harabasz Index (cluster separation).                                  | `0.0`                                  |
| **Lyrics & SemGrove (Semantic + Groove) Search** |                                                                                      |                                        |
| `MUSICSERVER_LYRICS_TIMEOUT`                | Timeout (seconds) for fetching embedded lyrics from the media server (Navidrome / Jellyfin / Emby / Lyrion). Increase if your server fetches lyrics on-the-fly via plugins that may take several seconds to respond. | `2.5` |
| `LYRICS_ENABLED`                            | When `false`, the lyrics transcription/embedding step is skipped entirely during analysis. | `true`                                |
| `LYRICS_API_ENABLE`                         | When `true`, fetches lyrics from external APIs (slots 1 & 2) before listening to the audio.                       | `true`               |
| `LYRICS_ASR_ENABLE`                         | When `false`, the audio is never used to understand the lyrics. Tracks with no media-server lyrics and no external-API lyrics are marked as instrumental (sentinel embedding) instead of being listened to. | `true` |
| `LYRICS_STUDENT_MIN_SINGING`                | How sure (0 to 1) the lyrics model must be that somebody sings, when it listens to a track without lyrics. Below this the track is treated as instrumental. Raise it if instrumental tracks show up in Lyrics Search, lower it if sung tracks are missing there. | `0.7` |
| `LYRICS_STUDENT_SURE_SINGING`               | From this value on (0 to 1) the lyrics model is trusted alone when it says that somebody sings. Between `LYRICS_STUDENT_MIN_SINGING` and this value it is not sure, and the voice detection decides (see `VAD_VOICE_RECOGNITION`). Set both to the same value to never ask the voice detection. | `0.9` |
| `LYRICS_STUDENT_MIN_FREE_RAM_GB`            | Free memory in GB needed to load the lyrics model. With less it is not loaded, the log shows an error, and the track is stored as instrumental so it is not analyzed again at every run. Lower it on a small machine that has a little less free memory. | `1.5` |
| `LYRICS_MUSICNN_SKIP`                       | When `true`, a MusicNN `instrumental` tag short-circuits lyrics analysis straight to the instrumental sentinel (no media-server / API / audio lookup). Set `false` to ignore the MusicNN tag and run the full lyrics pipeline on every track regardless. | `false` |
| `LYRICS_API_1_URL_TEMPLATE`                 | URL template for lyrics API slot 1. Use `{artist_param}`, `{title_param}` placeholders. e.g. `https://example.com/api/get?{artist_param}={artist}&{title_param}={title}` | `""` |
| `LYRICS_API_1_ARTIST_PARAM`                 | Query parameter name for the artist in API slot 1.                                        | `artist_name`                          |
| `LYRICS_API_1_TITLE_PARAM`                  | Query parameter name for the track title in API slot 1.                                   | `track_name`                           |
| `LYRICS_API_1_LYRICS_FIELD`                 | JSON field name containing the lyrics text in the API slot 1 response.                    | `plainLyrics`                          |
| `LYRICS_API_1_APIKEY_PARAM`                 | Query parameter name for the API key in slot 1 (leave empty if no key needed).            | `""`                                   |
| `LYRICS_API_1_APIKEY_VALUE`                 | API key value for slot 1.                                                                  | `""`                                   |
| `LYRICS_API_1_TIMEOUT`                      | HTTP timeout in seconds for API slot 1.                                                    | `5.0`                                  |
| `LYRICS_API_2_URL_TEMPLATE`                 | URL template for lyrics API slot 2 (fallback after slot 1).                               | `""`                                   |
| `LYRICS_API_2_ARTIST_PARAM`                 | Query parameter name for the artist in API slot 2.                                        | `artist`                               |
| `LYRICS_API_2_TITLE_PARAM`                  | Query parameter name for the track title in API slot 2.                                   | `title`                                |
| `LYRICS_API_2_LYRICS_FIELD`                 | JSON field name containing the lyrics text in the API slot 2 response.                    | `lyrics`                               |
| `LYRICS_API_2_APIKEY_PARAM`                 | Query parameter name for the API key in slot 2.                                            | `""`                                   |
| `LYRICS_API_2_APIKEY_VALUE`                 | API key value for slot 2.                                                                  | `""`                                   |
| `LYRICS_API_2_TIMEOUT`                      | HTTP timeout in seconds for API slot 2.                                                    | `5.0`                                  |
| `VAD_VOICE_RECOGNITION`                     | Minimum seconds of voiced audio Silero VAD must detect in a track. It is asked when the lyrics model is not sure that somebody sings, and before every transcription when a plugin brings its own ASR backend. Tracks below this threshold are treated as instrumental/ambient (the instrumental embedding sentinel is used instead). A track where MusiCNN found a vocalist always passes. Use this knob to fine-tune instrumental/ambient song recognition in the lyrics analysis pipeline. Setting it very high (e.g. `1000`) makes every unsure track without a vocalist instrumental, since no song can reach that much voiced audio within the 4-minute analysis clip. | `25` |
| `LYRICS_ASR_MIN_AVG_LOGPROB`                | Used only when a plugin brings its own ASR backend. General avg_logprob floor for ASR output. If the average over the track is below this threshold the transcript is dropped as likely hallucination and the track is treated as instrumental. Values are negative - closer to `0` is stricter (rejects more), more negative is looser (accepts more). `-1.0` is a permissive global floor that catches only truly degenerate transcriptions. | `-1.0` |
| `LYRICS_ASR_NON_ENGLISH_MIN_LOGPROB`        | Used only when a plugin brings its own ASR backend. Additional avg_logprob floor applied only when the backend reports a non-English language. Speech models are English-biased, so legitimate non-English transcriptions (CJK, Cyrillic, Arabic, etc.) naturally score lower in the `-0.5` to `-0.8` range; set this looser than the English floor (more negative) to avoid dropping valid foreign-language lyrics. Raise toward `-0.5` if you see garbage non-English transcriptions slipping through. | `-0.85` |
| `LYRICS_TEXT_MAX_COMPRESSION_RATIO`         | Compression ratio (zlib) used to filter out text that is not real lyrics. Highly repetitive content compresses far more than real lyrics, so text above this ratio is dropped before embedding. Set to `0` to disable the gate. | `15.0` |
| `LYRICS_MIN_CHARS_FOR_EMBEDDING`            | Minimum number of characters a transcript must have for the pipeline to compute a lyrics embedding. Below this the track is treated as having no usable lyrics and gets the instrumental sentinel. Char-based (not word-based) so CJK / Thai / Lao scripts are not spuriously dropped. | `250` |
| `LYRICS_LANG_CONFIDENCE_MIN`                | Minimum langdetect confidence for API / media-server lyrics to be accepted as real lyrics. Below this the text is dropped to the instrumental sentinel rather than letting unidentifiable junk pollute the embedding. Purely a quality gate (embedding is multilingual; no translation is performed). | `0.70` |
| `LYRICS_CJK_SCRIPT_MIN_RATIO`               | Minimum fraction of letters that must be CJK script (Hangul / kana / Han) for lyrics to be treated as genuine CJK regardless of what langdetect reports, letting code-mixed K-pop / J-pop bypass the confidence gate. Set `0` to disable. | `0.10` |
| `LYRICS_GTE_WARMUP_DURATION`                | Duration (seconds) to keep the gte-multilingual-base lyrics-search model loaded after last use. Auto-unloads after this idle period to free RAM. | `300` |
| `SEM_GROVE_WEIGHT_LYRICS`                   | Contribution of the lyrics embedding to the merged SemGrove cosine similarity (squared scale factor, [0.0–1.0]). Requires index rebuild after change. | `0.75` |
| `SEM_GROVE_WEIGHT_AUDIO`                    | Contribution of the MusicNN audio embedding to the merged SemGrove cosine similarity (squared scale factor, [0.0–1.0]). Requires index rebuild after change. | `0.25` |
| **Search by Recording (Neural Fingerprint)** |                                                                                           |                                        |
| `NEURAL_FINGERPRINT_ENABLED`                | Off by default. If false, the neural fingerprint stage of the analysis and its index build are skipped and Search by Recording leaves the menu, like `CLAP_ENABLED` and `LYRICS_ENABLED` do for their pages; turn it on from the Machine Learning Models switches of the setup wizard. Like every parameter here it is written to `app_config` on the first start that lacks it and read from there afterwards; a library that already holds neural fingerprints stores it as on, so upgrades never flip a model. | `false`                                |
| `SMART_FADE_ADVANCED`                       | Off by default. On, the analysis saves each song's beats, BPM and keys (overlapping 8-second windows, intro, outro) for smart fade: the transition reads the beats instead of tracking them live, the order uses the measured BPM and the intro and outro keys, and a beat mix avoids a moment where the two keys clash. Turning it on makes the next analysis visit every song once more (about 6 s for a 4-minute song). A song the analysis has not visited yet is analysed the first time a transition plays it (a few seconds more for that transition) and saved. Off, or for a song that cannot be analysed, smart fade uses the song-wide tempo and key as before. The last switch of the Machine Learning Models in the setup wizard, locked while `NEURAL_FINGERPRINT_ENABLED` is off. | `false`                                |
| **Hyperbolic Explorer**                     |                                                                                            |                                        |
| `HYPERBOLIC_DEFAULT_LIMIT`                  | Default number of tracks returned by a Hyperbolic Explorer query.                         | `50`                                   |
| `HYPERBOLIC_RADIAL_SPREAD`                  | Fraction of the radial range a candidate must move for the roots / niche modes to accept it, so the two modes visibly differ from plain similar. `0` keeps every mode hugging the seed's own radius. | `0.15` |
| `HYPERBOLIC_CANDIDATE_OVERFETCH`            | Candidate over-fetch multiplier before the hyperbolic re-ranking and de-duplication pass (roots / niche radius windows and the similar mode's pre-dedup slice). | `4`                                    |
| `HYPERBOLIC_RADIUS_SCALE`                   | Poincare projection scale. Leave at `0` to auto-calibrate once from the catalogue's real embedding-norm distribution and persist the result; set a number only to pin it manually. | `0` (auto) |
| `HYPERBOLIC_RADIUS_PERCENTILE`              | Percentile of the embedding-norm distribution used when auto-calibrating `HYPERBOLIC_RADIUS_SCALE`. | `95`                          |
| `HYPERBOLIC_TARGET_LEAF_SIZE`               | Below this many tracks a folder (mood, genre, subgenre) stops splitting and lists its tracks directly instead of generating named clusters. | `150`      |
| `HYPERBOLIC_MIN_CLUSTER_SIZE`               | Minimum songs a named cluster must hold to survive the tree build. Smaller clusters are pruned, and a subgenre (or genre) left with none is hidden entirely. | `20` |
| `HYPERBOLIC_TREE_WARMUP_DURATION`           | Seconds the Hyperbolic Explorer tree cache stays loaded after last use. Unlike the other indexes it is a fully materialized object tree, so it is lazy-loaded when the page opens and auto-unloaded after this idle period to free RAM. | `300` |
| `HYPERBOLIC_JOURNEY_DEFAULT_LENGTH`         | Default number of songs in a Geodesic Journey, both endpoints included. Steps are evenly spaced in hyperbolic arc length, so each one covers the same musical distance. | `25`     |
| `HYPERBOLIC_JOURNEY_ANCESTRY_DIVE`          | How much deeper than the true geodesic the walk dips toward the origin, through a bump that is zero at both endpoints. `0` is the exact shortest geodesic (which already bows toward the shared root); higher values buy a longer detour through more general territory. | `0.20` |
| `HYPERBOLIC_JOURNEY_PATH_SAMPLES`           | Samples of the ideal geodesic returned for the Poincare disk drawing. The whole geodesic lies in the 2-plane spanned by its endpoints, so these draw it exactly. | `96`               |
| `HYPERBOLIC_INDEX_CACHE_MB`                 | Process-wide memory cap (MB) for decoded Poincare index cell vectors. The cell directory and coarse centroids stay in memory; cell vectors are decoded on demand and evicted past this cap. | `256` |
| `HYPERBOLIC_JOURNEY_CANDIDATES_PER_STEP`    | Exact nearest candidates the Geodesic Journey pulls from the Poincare index per waypoint before content de-duplication and the per-artist cap. | `60` |
| **Plugin System**                           |                                                                                            |                                        |
| `PLUGINS_ENABLED`                           | Master switch for the plugin subsystem (discovery, loading, admin UI).                    | `true`                                 |
| `PLUGIN_DEFAULT_REPO_URL`                   | Default community catalog (a static Jellyfin-style `manifest.json`).                      | `https://raw.githubusercontent.com/NeptuneHub/AudioMuse-AI-plugins/main/manifest.json` |
| `PLUGIN_MAX_DOWNLOAD_MB`                    | Hard cap (MB) on a downloaded plugin package, to bound the DB blob and the extraction.    | `50`                                   |
| `PLUGIN_ALLOW_PIP`                          | Allow pip-installing plugin requirements into the plugin directory's `_lib`. Auto-disabled on frozen standalone builds, which cannot pip into the bundle. | `true`             |
| `PLUGIN_HTTP_CONNECT_TIMEOUT`               | Connect timeout (seconds) for plugin catalog/manifest/download HTTP calls.                | `10`                                   |
| `PLUGIN_HTTP_READ_TIMEOUT`                  | Read timeout (seconds) for plugin catalog/manifest/download HTTP calls.                   | `20`                                   |
| `PLUGIN_HTTP_RETRIES`                       | Retries for a failed plugin download before giving up (exponential backoff).              | `4`                                    |
| `PLUGIN_HTTP_BACKOFF`                       | Backoff factor between plugin download retries. `0.5` with 4 retries waits ~0, 0.5, 1, 2, 4s. | `0.5`                              |
| `PLUGIN_HTTP_FORCE_IPV4`                    | Pin all plugin HTTP traffic to IPv4. Default true because GitHub raw is often unreachable over IPv6 from a container with no IPv6 egress. Set false only on an IPv6-only host. | `true` |
| `PLUGIN_CATALOG_FETCH_WORKERS`              | Concurrency for resolving per-plugin manifests when building the catalog.                 | `8`                                    |
| `PLUGIN_CATALOG_CACHE_TTL`                  | Seconds the catalog's latest-version map is reused to flag "update available" on the Installed tab before a background refresh re-checks the repos. | `900`             |
| `PLUGIN_CATALOG_REFRESH_INTERVAL`           | Seconds between the web process's own background catalog refreshes, so update buttons appear even when nobody opens the Catalog tab. | `3600`               |
| `PLUGIN_BOOT_DB_WAIT_SECONDS`               | How long plugin boot waits for the database to accept connections before giving up.       | `60`                                   |
| `PLUGIN_BOOT_DB_WAIT_INTERVAL`              | Seconds between those database-readiness retries at plugin boot.                          | `2`                                    |


> ⚠️ **The only officially supported model is `qwen3.5:9b` or `qwen3.5:4b` for faster one**. Compatibility testing is done exclusively against it. Other models below were tested and may work, but **use them at your own risk** - issues opened for untested or arbitrary models could be closed. Different models behave differently and outputs vary between runs.

> ℹ️ **The models listed below were tested in the past and will not be retested going forward.** They are documented for reference only.

**Self-hosted (Ollama):** `gemma3:4b`, `ministral-3:3b` (fastest), plus: llama3.1:8b, llama3.2:1b/3b, gemma3:1b, qwen3:0.6b/1.7b, qwen2.5:1.5b, qwen3.5:0.8b/2b, deepseek-r1:1.5b, phi4-mini:3.8b, lfm2.5-thinking:1.2b.

**Cloud, tested March 2026:** `claude-sonnet-4.6` (best), `claude-haiku-4.5`, `gemini-3-flash-preview`. Earlier: mistral:7b, llama3.1:8b, gemini-2.5-pro, gemini-1.5-flash-latest.

You can use either an external AI API or self-host with Ollama - deployment example here:

* https://github.com/NeptuneHub/k3s-supreme-waffle/tree/main/ollama

## OpenAI-compatible hosted providers

AudioMuse-AI can use hosted services that expose an OpenAI-compatible chat completions API through the existing `OPENAI` provider. [Atlas Cloud](https://www.atlascloud.ai/?utm_source=github&utm_medium=link&utm_campaign=AudioMuse-AI) is one example: point `OPENAI_SERVER_URL` at its OpenAI-compatible endpoint and keep using a model that has been validated for AudioMuse-AI unless you have tested another model with your library.

Example Atlas Cloud configuration:

```env
AI_MODEL_PROVIDER=OPENAI
OPENAI_SERVER_URL=https://api.atlascloud.ai/v1/chat/completions
OPENAI_MODEL_NAME=qwen3.5:9b
OPENAI_API_KEY=<atlas-key>
```

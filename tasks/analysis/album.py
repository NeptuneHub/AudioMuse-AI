# AudioMuse-AI - https://github.com/NeptuneHub/AudioMuse-AI
# Copyright (C) 2025 NeptuneHub
# SPDX-License-Identifier: AGPL-3.0-only
#
# This program is free software: you can redistribute it and/or modify it under
# the terms of the GNU Affero General Public License v3.0. See the LICENSE file
# in the project root or <https://github.com/NeptuneHub/AudioMuse-AI/blob/main/LICENSE>

"""The per-album analysis job: FOR EACH SONG, run the stages that are missing.

One queue job per album. Each track gets a TrackPlan, then _analyze_single_track
runs the ordered stages: download -> MusiCNN -> identity resolve -> persist ->
CLAP -> lyrics -> plugin hook. A track that yields nothing is SKIPPED and
counted (error 2007), never failed; the album fails only on real errors, and a
job that dies before writing anything still leaves a FAILURE row so the parent
phase cannot count it as completed.

A database connectivity error is the one exception and is re-raised untouched at
every level, entry point included. Claiming only looks at NEW rows and reclaiming
only at RUNNING ones, so a FAILURE row written while the database is away is
never touched again: a two-second blip would permanently fail the album and count
it into the parent's failed tally. Left alone, the row stays RUNNING and the
queue requeues it.

Main Features:
* analyze_album_task: the queue entry point, binding the server context and
  guaranteeing a failure row on any pre-analysis crash other than a connectivity
  one.
* _analyze_single_track: the linear stage sequence, one `if plan.<stage>:` per
  stage; the fingerprint identity decision maps this server's file onto the
  union catalogue (same audio on N servers = ONE catalogue row).
* The album keeps the next DOWNLOADS_AHEAD tracks downloading, from before its
  first track, runs fpcalc on a MusiCNN track right after its download, and
  decodes the next one (fallback decoder included) as soon as the current track
  holds its audio, so at most one decoded buffer waits ahead. A background
  download with no file makes the track unavailable without a second request,
  and close never waits for transfers in flight. A lyrics-only track takes a
  slot but downloads only if it needs audio.
* The job runs BLAS on one thread (cpu_budget.single_thread_blas): the stages
  bring their own threads, and a multi-threaded BLAS beside them only added
  contention.
* A catalogued song without mood tags (plan.moods) runs MusiCNN again and only
  the tags are written: no identity decision, no new embedding, same row.
* Per-track map flush and temp-file cleanup in `finally`, so a Stop or a killed
  worker cannot strand a committed track without its mapping.
"""

import logging
import os
import uuid
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager
from contextvars import copy_context
from dataclasses import dataclass, field
from functools import partial
from tempfile import TemporaryDirectory
from threading import Event

import taskqueue
from cpu_budget import single_thread_blas

from config import (
    AUDIO_LOAD_TIMEOUT,
    TEMP_DIR,
    MOOD_LABELS,
    EMBEDDING_MODEL_PATH,
    PREDICTION_MODEL_PATH,
    OTHER_FEATURE_LABELS,
    PER_SONG_MODEL_RELOAD,
    LYRICS_ENABLED,
    ANALYSIS_MONITOR_DB_INTERVAL,
    CHROMAPRINT_COLLECTION_ENABLED,
    TASK_STATUS_RUNNING,
    TASK_STATUS_SUCCESS,
    TASK_STATUS_FAILURE,
    TASK_STATUS_REVOKED,
)

from flask_app import app
from database import (
    save_task_status,
    get_task_statuses,
)
from psycopg2 import InterfaceError, OperationalError

from error import error_manager
from error.error_dictionary import (
    ERR_ALBUM_ANALYSIS_FAILED,
    ERR_DB_CONNECTION,
    ERR_TRACK_NOT_ANALYZABLE,
)

from ..mediaserver import get_tracks_from_album, download_track, registry
from ..memory_utils import (
    cleanup_cuda_memory,
    SessionRecycler,
    comprehensive_memory_cleanup,
)
from .. import chromaprint, neural_fingerprint, smart_fade_analysis
from ..smart_fade_beats import BeatModelError, release_worker_gpu_model
from database import (
    persist_chromaprint,
    get_chromaprint,
    record_analysis_exclusion,
    save_neural_fingerprint,
)
from . import helper as _ah
from .helper import make_task_reporter, _bind_server_context
from ..task_run import TaskCancelled, make_cancel_check
from .song import (
    analyze_track_for_album,
    AudioNotDecodableError,
    AudioTooShortError,
    cleanup_musicnn_sessions,
    cleanup_optional_models,
    decode_audio_once,
    decode_prefetched_audio,
    extract_basic_features,
    resample_audio,
    robust_load_audio_with_fallback,
)


logger = logging.getLogger(__name__)

analyze_track = analyze_track_for_album


class TrackNotAnalyzable(Exception):
    def __init__(self, message, cacheable=False):
        super().__init__(message)
        self.cacheable = bool(cacheable)


class TrackSourceUnavailable(Exception):
    pass


def _stage_download(item, track_name_full, prefetched=None):
    path = prefetched.path if prefetched is not None else download_track(TEMP_DIR, item)
    if not path:
        raise TrackSourceUnavailable(f"source audio unavailable for {track_name_full}")
    return path


DOWNLOADS_AHEAD = 2
_NOT_FINGERPRINTED = object()


def _chromaprint_wanted():
    return CHROMAPRINT_COLLECTION_ENABLED and chromaprint.is_available()


@dataclass
class _PrefetchedTrack:
    directory: TemporaryDirectory
    fingerprint: bool
    downloaded: Event = field(default_factory=Event)
    path: str | None = None
    decoded: tuple | None = None
    chromaprint: object = _NOT_FINGERPRINTED
    download: Future | None = None
    decode: Future | None = None


class _AlbumAudioPrefetch:
    def __init__(self):
        self._downloads = ThreadPoolExecutor(max_workers=DOWNLOADS_AHEAD, thread_name_prefix='album-download')
        self._decoder = ThreadPoolExecutor(max_workers=1, thread_name_prefix='album-decode')
        self._pending = {}
        self._closed = Event()

    def _download(self, track, item):
        path = download_track(track.directory.name, item)
        if path and os.path.isfile(path):
            track.path = path
        track.downloaded.set()
        if track.path and track.fingerprint and not self._closed.is_set():
            track.chromaprint = chromaprint.compute(track.path)

    @staticmethod
    def _decode_file(path):
        try:
            return decode_prefetched_audio(path)
        except Exception as exc:
            logger.debug("Decoding %s ahead with the fallback decoder (%s)", os.path.basename(path), exc)
        if AUDIO_LOAD_TIMEOUT <= 0:
            return None
        try:
            return decode_audio_once(path)
        except Exception:
            logger.warning("Decoding %s ahead failed; the track decodes it again", path, exc_info=True)
            return None

    def _decode(self, track, decoder_ready):
        track.downloaded.wait()
        if track.path is None:
            return
        decoder_ready.wait()
        if not self._closed.is_set():
            track.decoded = self._decode_file(track.path)

    def fetch(self, index, item, fingerprint=False):
        if index in self._pending:
            return
        track = _PrefetchedTrack(
            TemporaryDirectory(prefix='album-audio-', dir=TEMP_DIR, ignore_cleanup_errors=True), fingerprint,
        )
        try:
            track.download = self._downloads.submit(copy_context().run, self._download, track, item.copy())
        except Exception:
            track.directory.cleanup()
            raise
        track.download.add_done_callback(lambda _future: track.downloaded.set())
        self._pending[index] = track

    def decode(self, index, decoder_ready):
        track = self._pending.get(index)
        if track is not None and track.decode is None:
            track.decode = self._decoder.submit(self._decode, track, decoder_ready)

    @contextmanager
    def take(self, index):
        track = self._pending.pop(index, None)
        if track is None:
            yield None
            return
        try:
            track.download.result()
            if track.decode is not None:
                track.decode.result()
        except Exception:
            logger.warning("Audio prefetch failed; downloading in the track stage", exc_info=True)
            track.directory.cleanup()
            yield None
            return
        if track.path is not None and not os.path.isfile(track.path):
            track.path = None
        try:
            yield track
        finally:
            track.directory.cleanup()

    @staticmethod
    def _discard(track):
        futures = [future for future in (track.download, track.decode) if future is not None]

        def cleanup(_future):
            if all(future.done() for future in futures):
                track.directory.cleanup()

        for future in futures:
            future.add_done_callback(cleanup)

    def close(self):
        self._closed.set()
        self._downloads.shutdown(wait=False, cancel_futures=True)
        self._decoder.shutdown(wait=False, cancel_futures=True)
        for track in self._pending.values():
            self._discard(track)
        self._pending.clear()


def _stage_collect_chromaprint(item, path, track_name_full, computed=_NOT_FINGERPRINTED):
    if not (path and _chromaprint_wanted()):
        return
    from ..mediaserver import context as server_context

    server_id = server_context.active_server_id() or registry.get_default_server_id()
    provider_id = _ah.provider_item_id(item)
    existing = get_chromaprint(server_id, provider_id) if server_id else None
    if existing is not None:
        item['_chromaprint'] = existing
        return
    blob = chromaprint.compute(path) if computed is _NOT_FINGERPRINTED else computed
    item['_chromaprint'] = blob
    if blob:
        logger.info("Calculated Chromaprint for '%s'", track_name_full)
    else:
        logger.warning("Could not calculate Chromaprint for '%s'", track_name_full)
    if server_id:
        persist_chromaprint(server_id, provider_id, blob)


def _stage_musicnn(path, track_name_full, plan, model_paths, session_recycler,
                   onnx_sessions, album_name, native_audio=None, native_sr=None):
    onnx_sessions = _ah.ensure_musicnn_sessions(
        onnx_sessions, model_paths, session_recycler, album_name
    )
    try:
        if plan.lyrics:
            analysis, embedding, track_audio, track_sr = analyze_track(
                path, MOOD_LABELS, model_paths,
                onnx_sessions=onnx_sessions, return_audio=True,
                native_audio=native_audio, native_sr=native_sr,
                basic_features=plan.musicnn,
            )
        else:
            analysis, embedding = analyze_track(
                path, MOOD_LABELS, model_paths, onnx_sessions=onnx_sessions,
                native_audio=native_audio, native_sr=native_sr,
                basic_features=plan.musicnn,
            )
            track_audio = track_sr = None
    except AudioNotDecodableError as exc:
        raise TrackNotAnalyzable(str(exc), cacheable=True) from exc
    if analysis is None:
        raise TrackNotAnalyzable(
            f"analysis produced no result for {track_name_full}", cacheable=False
        )
    session_recycler.increment()
    cleanup_cuda_memory(force=False)
    return onnx_sessions, analysis, embedding, track_audio, track_sr


def _stage_identity(item, plan, track_name_full, musicnn_embedding, fingerprint_index,
                    pending_track_maps, track_duration=None):
    from ..mediaserver import context as server_context

    source_server_id = (
        server_context.active_server_id() or registry.get_default_server_id()
    )
    if fingerprint_index is None:
        fingerprint_index = _ah.load_fingerprint_index()
    kind, track_id_str, provider_id = _ah.resolve_track_identity(
        fingerprint_index, musicnn_embedding, item, source_server_id,
        duration=track_duration,
    )
    if source_server_id:
        tier = 'analysis' if kind == 'unsignable' else 'fingerprint'
        pending_track_maps.setdefault(source_server_id, {})[provider_id] = (
            track_id_str, tier, item.get('FilePath')
        )

    if kind == 'existing':
        plan = _ah.replan_for_catalogue_row(plan, track_id_str)
        logger.info(
            "'%s' is already catalogued as %s; running only its missing stages (%s).",
            track_name_full, track_id_str, plan.describe(),
        )
        return fingerprint_index, plan, track_id_str, False
    if kind == 'unsignable':
        logger.warning(
            "No embedding signature for '%s'; catalogued under the "
            "server-scoped id %s so it is not re-analyzed forever.",
            track_name_full, track_id_str,
        )
    return fingerprint_index, plan, track_id_str, True


def _stage_persist_musicnn(item, track_name_full, track_id_str, musicnn_analysis,
                           top_moods, musicnn_embedding):
    logger.info(
        "SUCCESSFULLY ANALYZED '%s' as %s: tempo %.2f, energy %.4f, key %s %s",
        track_name_full, track_id_str,
        musicnn_analysis['tempo'], musicnn_analysis['energy'],
        musicnn_analysis['key'], musicnn_analysis['scale'],
    )
    logger.info("-- moods %s", top_moods)
    _ah.persist_musicnn_results(
        item, musicnn_analysis, top_moods, musicnn_embedding,
        _ah.ZERO_OTHER_FEATURES,
    )


def _stage_moods(track_id_str, track_name_full, top_moods):
    if not _ah.refresh_moods(track_id_str, top_moods):
        logger.warning("  - Mood tags of '%s' were not saved for %s", track_name_full, track_id_str)
        return False
    logger.info("  - Mood tags stored for '%s': %s", track_name_full, top_moods)
    return True


def _base_features_from(analysis):
    if not analysis:
        return None
    values = (
        analysis.get('tempo'), analysis.get('energy'),
        analysis.get('key'), analysis.get('scale'),
    )
    return None if any(v is None for v in values) else values


def _stage_base(path, track_id_str, track_name_full, native_audio=None, native_sr=None,
                precomputed=None):
    if precomputed is not None:
        tempo, energy, musical_key, scale = precomputed
    else:
        if native_audio is not None and native_sr is not None:
            audio, sr = resample_audio(native_audio, native_sr, 16000), 16000
        else:
            audio, sr = robust_load_audio_with_fallback(path, target_sr=16000)
        if audio is None or audio.size == 0:
            logger.warning(
                "  - Could not decode audio to recompute base features for '%s'",
                track_name_full,
            )
            return False
        tempo, energy, musical_key, scale = extract_basic_features(audio, sr)
    if _ah.refresh_base_features(track_id_str, tempo, energy, musical_key, scale):
        logger.info(
            "  - Base features stored for '%s': tempo %.2f, energy %.4f, key %s %s",
            track_name_full, tempo, energy, musical_key, scale,
        )
        return True
    return False


def _stage_clap(path, track_id_str, track_name_full, clap_label_embeddings,
                native_audio=None, native_sr=None):
    embedding = _ah.run_clap_for_track(
        path, track_name_full, native_audio=native_audio, native_sr=native_sr
    )
    if embedding is None:
        logger.warning(
            "  - CLAP produced no embedding for '%s'; its other stages still run "
            "and CLAP is retried on the next run", track_name_full,
        )
        return None, False
    if not _ah.persist_clap_embedding(track_id_str, embedding):
        return embedding, False
    other_features = _ah.compute_other_features_str(
        embedding, clap_label_embeddings, OTHER_FEATURE_LABELS
    )
    logger.info(f"  - Other Features: {other_features}")
    _ah.refresh_other_features(track_id_str, other_features)
    return embedding, True


def _stage_neural_fingerprint(track_id_str, track_name_full, native_audio, native_sr):
    if native_audio is None or not native_sr:
        logger.warning("  - Neural fingerprint skipped for '%s': no decoded audio", track_name_full)
        return False
    try:
        blob = neural_fingerprint.fingerprint_track(native_audio, native_sr, track_name_full)
    except OperationalError:
        raise
    except Exception:
        logger.exception("  - Neural fingerprint failed for '%s'; retried on the next run", track_name_full)
        return False
    if blob is None:
        return False
    if not save_neural_fingerprint(track_id_str, blob):
        logger.warning(
            "  - Neural fingerprint for '%s' not saved: the track has no embedding row yet", track_name_full
        )
        return False
    logger.info("  - Neural fingerprint saved (%d KB)", len(blob) // 1024)
    return True


def _stage_smart_fade(track_id, name, audio, rate):
    complete = not AUDIO_LOAD_TIMEOUT or len(audio) / rate < AUDIO_LOAD_TIMEOUT - 1
    try:
        profile = smart_fade_analysis.analyze(audio, rate, complete=complete)
    except BeatModelError:
        return False
    except Exception:
        logger.exception("Smart Fade analysis failed for '%s'", name)
        return False
    if not smart_fade_analysis.persist(track_id, profile):
        logger.warning("Smart Fade analysis of '%s' was not saved: no score row for %s", name, track_id)
        return False
    bpm = profile['summary']['bpm']
    key = profile['summary']['key']
    logger.info("  - Smart Fade BPM saved for '%s' (%s)", name, f'{bpm:.2f}' if bpm is not None else 'unknown')
    logger.info("  - Smart Fade key saved for '%s' (%s)", name, ' '.join(key[:2]) if key else 'unknown')
    return True


def _stage_lyrics(item, path, track_audio, track_sr, track_name_full, top_moods,
                  ensure_download):
    try:
        saved = _ah.run_lyrics_for_track(
            item, path, track_audio, track_sr, track_name_full,
            robust_load_audio_with_fallback, top_moods=top_moods, download_fn=ensure_download,
        )
    except AudioNotDecodableError as exc:
        raise TrackNotAnalyzable(str(exc), cacheable=True) from exc
    if not saved:
        logger.info(
            "  - No lyrics for '%s' (instrumental or ungradable transcript); "
            "its other stages still run", track_name_full,
        )
    return bool(saved)


def _analyze_single_track(
    item, plan, track_name_full, album_id, album_name, parent_task_id, top_n_moods,
    model_paths, session_recycler, onnx_sessions, fingerprint_index,
    clap_label_embeddings, existing_top_moods_by_id, pending_track_maps,
    *, prefetched=None, start_prefetch=None,
):
    track_id_str = _ah.catalog_item_id(item)
    path = None
    track_audio = track_sr = None
    native_audio = native_sr = None
    musicnn_analysis = musicnn_embedding = None
    base_features = None
    clap_embedding = None
    top_moods = None
    produced = False
    audio_undecodable = False
    decoded = None
    decoder_ready = Event()
    try:
        if start_prefetch is not None:
            start_prefetch(decoder_ready)

        if plan.needs_audio:
            path = _stage_download(item, track_name_full, prefetched)
            if prefetched is not None:
                decoded, prefetched.decoded = prefetched.decoded, None
                if decoded is not None:
                    decoder_ready.set()

        if plan.musicnn:
            _stage_collect_chromaprint(
                item, path, track_name_full,
                prefetched.chromaprint if prefetched is not None else _NOT_FINGERPRINTED,
            )

        if plan.needs_audio:
            native_audio, native_sr = decoded if decoded is not None else decode_audio_once(path)
            decoded = None
            decoder_ready.set()
            audio_undecodable = native_audio is None
            if audio_undecodable:
                logger.warning(
                    "  - Audio for '%s' could not be decoded; every stage that needs "
                    "it is skipped instead of re-reading the file.", track_name_full
                )
                raise TrackNotAnalyzable(
                    f"no decodable audio for {track_name_full}", cacheable=True
                )

        def ensure_download():
            nonlocal path
            if path is None:
                path = download_track(TEMP_DIR, item)
            return path

        if plan.musicnn or plan.moods:
            onnx_sessions, musicnn_analysis, musicnn_embedding, track_audio, track_sr = (
                _stage_musicnn(
                    path, track_name_full, plan, model_paths, session_recycler,
                    onnx_sessions, album_name,
                    native_audio=native_audio, native_sr=native_sr,
                )
            )
            top_moods = _ah.top_moods_from(musicnn_analysis, top_n_moods)

        if plan.musicnn:
            produced = True
            fingerprint_index, plan, track_id_str, keep_analysis = _stage_identity(
                item, plan, track_name_full, musicnn_embedding, fingerprint_index,
                pending_track_maps,
                track_duration=musicnn_analysis.get('duration_seconds'),
            )
            base_features = _base_features_from(musicnn_analysis)
            if not keep_analysis:
                musicnn_analysis = musicnn_embedding = None
            if not plan.any_stage:
                return onnx_sessions, fingerprint_index
        elif plan.moods:
            musicnn_analysis = musicnn_embedding = None
        else:
            top_moods = existing_top_moods_by_id.get(track_id_str) or None
            logger.info(
                "SKIPPED MusiCNN for '%s' (already analyzed); running %s",
                track_name_full, plan.describe(),
            )

        if musicnn_analysis is not None:
            _stage_persist_musicnn(
                item, track_name_full, track_id_str, musicnn_analysis,
                top_moods, musicnn_embedding,
            )

        if plan.moods:
            produced = _stage_moods(track_id_str, track_name_full, top_moods) or produced

        if plan.base:
            produced = _stage_base(
                path, track_id_str, track_name_full,
                native_audio=native_audio, native_sr=native_sr,
                precomputed=base_features,
            ) or produced

        if plan.clap:
            clap_embedding, clap_saved = _stage_clap(
                path, track_id_str, track_name_full, clap_label_embeddings,
                native_audio=native_audio, native_sr=native_sr,
            )
            produced = produced or clap_saved

        if plan.neural:
            produced = _stage_neural_fingerprint(
                track_id_str, track_name_full, native_audio, native_sr
            ) or produced

        if plan.smart_fade:
            produced = _stage_smart_fade(track_id_str, track_name_full, native_audio, native_sr) or produced

        if plan.lyrics:
            if track_audio is None and native_audio is not None and native_sr:
                track_audio = resample_audio(native_audio, native_sr, 16000)
                track_sr = 16000
            native_audio = None
            produced = _stage_lyrics(
                item, path, track_audio, track_sr, track_name_full, top_moods,
                ensure_download,
            ) or produced
            decoder_ready.set()

        if not produced:
            raise TrackNotAnalyzable(
                f"no stage produced anything for {track_name_full}",
                cacheable=audio_undecodable,
            )

        _ah.run_song_analyzed_hook(
            item, path, musicnn_analysis, musicnn_embedding, clap_embedding,
            top_moods, album_id, album_name, parent_task_id,
        )
        return onnx_sessions, fingerprint_index
    except AudioTooShortError as exc:
        raise TrackNotAnalyzable(
            f"{track_name_full} is too short: {exc}",
            cacheable=not _ah.listed_as_longer(item, exc.seconds),
        ) from exc
    finally:
        decoder_ready.set()
        if path and os.path.exists(path):
            try:
                os.remove(path)
            except OSError as e:
                logger.warning(
                    "Could not remove temp audio %s (%s); clean_temp sweeps it next run.",
                    path, e,
                )


def analyze_album_task(album_id, album_name, top_n_moods, parent_task_id, server_id=None):
    from tasks.mediaserver import context as server_context

    try:
        with server_context.use_server(_bind_server_context(server_id)), single_thread_blas():
            return _analyze_album_task_impl(album_id, album_name, top_n_moods, parent_task_id)
    except (OperationalError, InterfaceError, TaskCancelled):
        raise
    except Exception as e:
        _record_album_error_on_row(album_id, album_name, parent_task_id, e)
        raise


def _record_album_error_on_row(album_id, album_name, parent_task_id, exc):
    current_task_id = taskqueue.current_task_id()
    if current_task_id is None:
        return
    try:
        with app.app_context():
            ids = [current_task_id]
            if parent_task_id:
                ids.append(parent_task_id)
            statuses = get_task_statuses(ids)
            if parent_task_id and (
                parent_task_id not in statuses
                or statuses.get(parent_task_id)
                in (TASK_STATUS_SUCCESS, TASK_STATUS_FAILURE, TASK_STATUS_REVOKED)
            ):
                return
            err = error_manager.from_exception(
                exc, code=error_manager.classify(exc, ERR_ALBUM_ANALYSIS_FAILED),
                logger=logger,
            )
            save_task_status(
                current_task_id,
                "album_analysis",
                TASK_STATUS_RUNNING,
                parent_task_id=parent_task_id,
                sub_type_identifier=album_id,
                progress=0,
                details={
                    "album_name": album_name,
                    "message": f"Album '{album_name}' failed before analysis could start.",
                    "error": err,
                },
            )
    except Exception:
        logger.exception(
            "Could not record the error for album '%s' on its row; the queue still "
            "fails the row, with only the exception text", album_name,
        )


def _analyze_album_task_impl(album_id, album_name, top_n_moods, parent_task_id):
    from ..clap_analyzer import is_clap_available

    claimed_task_id = taskqueue.current_task_id()
    current_task_id = claimed_task_id or str(uuid.uuid4())

    with app.app_context():
        cancel, close_cancel = make_cancel_check(
            claimed_task_id, parent_task_id, every_seconds=ANALYSIS_MONITOR_DB_INTERVAL,
        )
        cancel(force=True)
        tracks_analyzed_count, tracks_skipped_count = 0, 0
        tracks_not_analyzable_count = 0
        model_paths = {'embedding': EMBEDDING_MODEL_PATH, 'prediction': PREDICTION_MODEL_PATH}
        onnx_sessions = None
        recycle_interval = 1 if PER_SONG_MODEL_RELOAD else 20
        session_recycler = SessionRecycler(recycle_interval=recycle_interval)

        log_and_update_album_task = make_task_reporter(
            current_task_id, "album_analysis",
            "Album analysis task started.",
            parent_task_id=parent_task_id, sub_type_identifier=album_id,
            base_details={"album_name": album_name},
            prefix=f"AlbumTask-{current_task_id}-{album_name}",
            min_db_interval=ANALYSIS_MONITOR_DB_INTERVAL,
        )
        pending_track_maps = {}
        map_flush_errors = []
        prefetch = None
        try:
            log_and_update_album_task(f"Fetching tracks for album: {album_name}", 5)
            tracks = get_tracks_from_album(album_id)
            if not tracks:
                return {
                    "status": TASK_STATUS_SUCCESS,
                    "message": f"No tracks found for album: {album_name}",
                    "tracks_analyzed": 0,
                }

            total_tracks_in_album = len(tracks)
            (
                existing_track_ids_set,
                missing_clap_ids_set,
                missing_lyrics_ids_set,
                missing_base_ids_set,
                clap_label_embeddings,
                existing_top_moods_by_id,
                missing_neural_ids_set,
                missing_smart_fade_ids_set,
                missing_mood_ids_set,
            ) = _ah.build_album_plan(album_name, tracks, top_n_moods, LYRICS_ENABLED)
            analysis_exclusions = _ah.load_album_analysis_exclusions(tracks)

            _ah.upsert_artist_mappings_for_tracks(tracks, album_name=album_name)

            plan_for_id = partial(
                _ah.plan_track_stages,
                existing_ids=existing_track_ids_set,
                missing_clap_ids=missing_clap_ids_set,
                missing_lyrics_ids=missing_lyrics_ids_set,
                missing_base_ids=missing_base_ids_set,
                lyrics_enabled=LYRICS_ENABLED,
                missing_neural_ids=missing_neural_ids_set,
                missing_smart_fade_ids=missing_smart_fade_ids_set,
                missing_mood_ids=missing_mood_ids_set,
            )
            prefetch = _AlbumAudioPrefetch()

            def prefetch_next(index, decoder_ready):
                try:
                    upcoming_count = 0
                    for next_index in range(index + 1, total_tracks_in_album + 1):
                        upcoming = tracks[next_index - 1]
                        exclusion = analysis_exclusions.get(_ah.provider_item_id(upcoming))
                        if exclusion and _ah.analysis_exclusion_matches(upcoming, exclusion):
                            continue
                        upcoming_plan = plan_for_id(_ah.catalog_item_id(upcoming))
                        if not upcoming_plan.any_stage:
                            continue
                        if upcoming_plan.needs_audio:
                            prefetch.fetch(next_index, upcoming, upcoming_plan.musicnn and _chromaprint_wanted())
                            if not upcoming_count:
                                prefetch.decode(next_index, decoder_ready)
                        upcoming_count += 1
                        if upcoming_count == DOWNLOADS_AHEAD:
                            return
                except Exception:
                    logger.warning("Could not schedule audio prefetch", exc_info=True)

            album_start = Event()
            album_start.set()
            prefetch_next(0, album_start)

            fingerprint_index = None
            failed_tracks = []
            unavailable_tracks = []

            for idx, item in enumerate(tracks, 1):
                cancel()

                track_name_full = f"{item['Name']} by {item.get('AlbumArtist', 'Unknown')}"
                provider_id = _ah.provider_item_id(item)
                exclusion = analysis_exclusions.get(provider_id)
                if exclusion and _ah.analysis_exclusion_matches(item, exclusion):
                    tracks_not_analyzable_count += 1
                    logger.info(
                        "Skipping '%s' - previously marked as not analyzable "
                        "for this music server.", track_name_full
                    )
                    continue
                if exclusion:
                    logger.info(
                        "Retrying '%s' because its provider metadata changed "
                        "since the not-analyzable marker was written.", track_name_full
                    )
                plan = plan_for_id(_ah.catalog_item_id(item))

                if not plan.any_stage:
                    tracks_skipped_count += 1
                    status_parts = _ah.build_feature_status_parts(
                        is_clap_available(), LYRICS_ENABLED, include_check_marks=True,
                        neural_available=neural_fingerprint.is_available(),
                        smart_fade_available=smart_fade_analysis.available(),
                    )
                    logger.info(
                        f"Skipping '{track_name_full}' - all analyses complete ({', '.join(status_parts)})"
                    )
                    continue

                log_and_update_album_task(
                    f"Analyzing track: {track_name_full} ({idx}/{total_tracks_in_album})",
                    10 + int(85 * (idx / float(total_tracks_in_album))),
                    current_track_name=track_name_full,
                )

                try:
                    with prefetch.take(idx) as prefetched:
                        onnx_sessions, fingerprint_index = _analyze_single_track(
                            item, plan, track_name_full, album_id, album_name,
                            parent_task_id, top_n_moods, model_paths, session_recycler,
                            onnx_sessions, fingerprint_index, clap_label_embeddings,
                            existing_top_moods_by_id, pending_track_maps,
                            prefetched=prefetched,
                            start_prefetch=partial(prefetch_next, idx),
                        )
                    tracks_analyzed_count += 1
                except (OperationalError, InterfaceError):
                    raise
                except TrackNotAnalyzable as e:
                    error_manager.record(
                        ERR_TRACK_NOT_ANALYZABLE, str(e), logger=logger, level=logging.WARNING
                    )
                    if e.cacheable:
                        from ..mediaserver import context as server_context

                        server_id = (
                            server_context.active_server_id()
                            or registry.get_default_server_id()
                        )
                        metadata = _ah.analysis_exclusion_metadata(item)
                        record_analysis_exclusion(
                            server_id,
                            provider_id,
                            duration_seconds=metadata['duration_seconds'],
                            title=metadata['title'],
                            artist=metadata['artist'],
                            reason_code=ERR_TRACK_NOT_ANALYZABLE,
                        )
                    tracks_not_analyzable_count += 1
                except TrackSourceUnavailable:
                    logger.warning(
                        "Source audio unavailable for '%s' (deleted or moved on the "
                        "server); skipping it and continuing with the album.",
                        track_name_full,
                    )
                    unavailable_tracks.append(track_name_full)
                except Exception as e:
                    logger.exception(
                        f"Track analysis failed for '{track_name_full}'; continuing with the next track."
                    )
                    failed_tracks.append(f"{track_name_full}: {e}")
                finally:
                    _ah.flush_pending_track_maps(
                        pending_track_maps, map_flush_errors, album_name
                    )

            _ah.flush_pending_track_maps(pending_track_maps, map_flush_errors, album_name)

            cleanup_musicnn_sessions(onnx_sessions, context="album end")
            onnx_sessions = None
            cleanup_optional_models(context="album end")
            comprehensive_memory_cleanup(force_cuda=True, reset_onnx_pool=True)

            _ah.raise_album_failures(failed_tracks, map_flush_errors, total_tracks_in_album)

            album_had_reachable_tracks = bool(
                tracks_analyzed_count or tracks_skipped_count or tracks_not_analyzable_count
            )
            if unavailable_tracks and not album_had_reachable_tracks:
                raise RuntimeError(
                    f"Every track in '{album_name}' was unavailable for download "
                    f"({len(unavailable_tracks)}/{total_tracks_in_album}); the album "
                    "source appears entirely missing from the server."
                )

            summary = {
                "tracks_analyzed": tracks_analyzed_count,
                "tracks_skipped": tracks_skipped_count,
                "tracks_not_analyzable": tracks_not_analyzable_count,
                "tracks_unavailable": len(unavailable_tracks),
                "total_tracks_in_album": total_tracks_in_album,
            }
            completion_message = f"Album '{album_name}' analysis complete."
            if tracks_not_analyzable_count:
                completion_message += (
                    f" {tracks_not_analyzable_count}/{total_tracks_in_album} track(s) carried no "
                    "analyzable audio and were skipped."
                )
            if unavailable_tracks:
                completion_message += (
                    f" {len(unavailable_tracks)}/{total_tracks_in_album} track(s) were "
                    "unavailable on the server and were skipped."
                )
            return {"status": TASK_STATUS_SUCCESS, "message": completion_message, **summary}

        except (OperationalError, InterfaceError) as e:
            error_manager.from_exception(e, code=ERR_DB_CONNECTION, logger=logger)
            raise
        except TaskCancelled:
            _ah.flush_pending_track_maps(pending_track_maps, map_flush_errors, album_name)
            raise
        except Exception as e:
            err = error_manager.from_exception(
                e, code=error_manager.classify(e, ERR_ALBUM_ANALYSIS_FAILED), logger=logger
            )
            log_and_update_album_task(
                f"Failed to analyze album '{album_name}': {e}",
                log_and_update_album_task.state['progress'],
                error=err, force=True,
            )
            raise
        finally:
            close_cancel()
            release_worker_gpu_model()
            if prefetch is not None:
                prefetch.close()
            cleanup_musicnn_sessions(onnx_sessions, context="finally")
            onnx_sessions = None
            try:
                comprehensive_memory_cleanup(force_cuda=True, reset_onnx_pool=True)
            except Exception as e:
                logger.warning(f"Error during final comprehensive cleanup: {e}")
            cleanup_optional_models(context="finally")

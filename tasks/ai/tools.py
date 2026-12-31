# AudioMuse-AI - https://github.com/NeptuneHub/AudioMuse-AI
# Copyright (C) 2025 NeptuneHub
# SPDX-License-Identifier: AGPL-3.0-only
#
# This program is free software: you can redistribute it and/or modify it under
# the terms of the GNU Affero General Public License v3.0. See the LICENSE file
# in the project root or <https://github.com/NeptuneHub/AudioMuse-AI/blob/main/LICENSE>

"""The searches behind an AI playlist, dispatched by name.

``planner`` turns the request into calls to seed_search, text_match,
knowledge_lookup and search_database; execute_mcp_tool runs one of them on the
grounded implementations in ``tool_impl``. The language model never sees these
names: it fills in the form of ``request_form``.

Main Features:
* execute_mcp_tool converts normalized energy 0..1 to raw score units before search_database, expands female/male voice spelling variants deterministically, passes exclude_artists/exclude_genres through as hard SQL cuts, and rejects year-only text_match queries (routing them to search_database); all failures return a generic error, never a traceback.
* A multi-seed seed_search interleaves the results name by name (deduplicated), so every name gets songs instead of the first one filling the list; the seeds of one album count as one name. similar_artists is how many artists an artist seed brings. blend_mode 'journey' walks the song path from the first seed to the second instead.
* search_database energy 0..1 is a library percentile (calibration.energy_to_raw); duration_min/duration_max (seconds) and added_within_days are plain SQL bounds; artist is one name or a list of names. An artist search that finds nothing is repeated with a whole-word match of the name. text_match takes an internal steering list (SAE concepts) that the planner adds for named instruments.
"""

import logging
import re
from typing import Dict, List, Optional

import config

from tasks.ai.tool_impl import (
    _ai_brainstorm_sync,
    _artist_similarity_api_sync,
    _database_genre_query_sync,
    _journey_sync,
    _lyrics_search_sync,
    _song_alchemy_sync,
    _song_similarity_api_sync,
    _text_search_sync,
)
from tasks.ai.calibration import energy_to_raw

logger = logging.getLogger(__name__)


_YEAR_ONLY_RE = re.compile(
    r"^(songs?\s+(from\s+)?)?(\d{4})\s*(songs?|music|tracks?)?$",
    re.IGNORECASE,
)

_VOICE_SPELLING_GROUPS = [
    [v for v in config.VOICE_VOCAB if v.startswith('female')],
    [v for v in config.VOICE_VOCAB if v.startswith('male')],
]


def _expand_voice_spellings(voices) -> Optional[List[str]]:
    if not voices:
        return None
    out = [v for v in voices if isinstance(v, str) and v.strip()]
    lows = {v.strip().lower() for v in out}
    for group in _VOICE_SPELLING_GROUPS:
        if any(g.lower() in lows for g in group):
            for g in group:
                if g.lower() not in lows:
                    out.append(g)
                    lows.add(g.lower())
    return out or None


def _default_text_mode() -> str:
    if config.CLAP_ENABLED:
        return "audio"
    if config.LYRICS_ENABLED:
        return "lyrics"
    return "audio"


def _seed_to_alchemy_item(seed: Dict) -> Optional[Dict]:
    if not isinstance(seed, dict):
        return None
    stype = (seed.get("type") or "").lower()
    if stype == "artist":
        name = (seed.get("name") or seed.get("artist") or seed.get("id") or "").strip()
        if not name:
            return None
        return {"type": "artist", "id": name}
    if stype == "song":
        title = (seed.get("title") or seed.get("song_title") or "").strip()
        artist = (seed.get("artist") or seed.get("song_artist") or "").strip()
        if not title or not artist:
            return None
        return {"type": "song", "id": f"{title} by {artist}"}
    return None


def _interleave_unique(song_lists: List[List[Dict]]) -> List[Dict]:
    merged: List[Dict] = []
    ids_seen: set = set()
    for rank in range(max((len(songs) for songs in song_lists), default=0)):
        for songs in song_lists:
            if rank >= len(songs):
                continue
            iid = songs[rank].get("item_id")
            if iid and iid not in ids_seen:
                merged.append(songs[rank])
                ids_seen.add(iid)
    return merged


def _dispatch_seed_search(tool_args: Dict, ai_config: Dict) -> Dict:
    seeds = tool_args.get("seeds") or []
    if not seeds:
        return {"songs": [], "message": "seed_search: no seeds provided"}

    blend_mode = (tool_args.get("blend_mode") or "union").lower()
    get_songs = int(tool_args.get("get_songs", 200) or 200)
    subtract = tool_args.get("subtract") or []

    if blend_mode == "journey" and len(seeds) >= 2:
        length = int(tool_args.get("journey_length") or config.INSTANT_PLAYLIST_DEFAULT_N_RESULTS)
        return _journey_sync(seeds[0], seeds[-1], length)

    if blend_mode == "alchemy" or (blend_mode == "subtract" and subtract):
        add_items = [it for it in (_seed_to_alchemy_item(s) for s in seeds) if it]
        sub_items = [it for it in (_seed_to_alchemy_item(s) for s in subtract) if it]
        if blend_mode == "alchemy" and len(add_items) < 2:
            blend_mode = "union"
        elif blend_mode == "subtract" and not sub_items:
            return {
                "songs": [],
                "message": "seed_search(subtract): subtract list was empty after validation",
            }
        else:
            return _song_alchemy_sync(add_items, sub_items, get_songs)

    songs_of_name: Dict = {}
    messages: List[str] = []
    per_seed_budget = max(50, get_songs)
    similar_artists = int(tool_args.get("similar_artists") or 15)

    for place, seed in enumerate(seeds):
        if not isinstance(seed, dict):
            continue
        stype = (seed.get("type") or "").lower()
        if stype == "song":
            title = (seed.get("title") or seed.get("song_title") or "").strip()
            artist = (seed.get("artist") or seed.get("song_artist") or "").strip()
            if not title or not artist:
                messages.append(f"seed_search: skipping malformed song seed {seed}")
                continue
            res = _song_similarity_api_sync(title, artist, per_seed_budget)
        elif stype == "artist":
            name = (seed.get("name") or seed.get("artist") or seed.get("id") or "").strip()
            if not name:
                messages.append(f"seed_search: skipping malformed artist seed {seed}")
                continue
            res = _artist_similarity_api_sync(name, similar_artists, per_seed_budget)
        else:
            messages.append(f"seed_search: unknown seed type '{stype}', skipping")
            continue

        if res.get("message"):
            messages.append(res["message"])
        songs_of_name.setdefault(seed.get("album") or place, []).append(res.get("songs") or [])

    all_songs = _interleave_unique([_interleave_unique(lists) for lists in songs_of_name.values()])
    if not all_songs:
        return {
            "songs": [],
            "message": "seed_search(union) found no songs across seeds\n" + "\n".join(messages),
        }
    return {
        "songs": all_songs[: get_songs * len(seeds)],
        "message": f"seed_search(union) collected {len(all_songs)} unique songs across {len(seeds)} seed(s)\n"
        + "\n".join(messages),
    }


def _dispatch_text_match(tool_args: Dict, ai_config: Dict) -> Dict:
    query = (tool_args.get("query") or "").strip()
    if not query:
        return {"songs": [], "message": "text_match: empty query"}

    mode = (tool_args.get("mode") or _default_text_mode()).lower()
    get_songs = int(tool_args.get("get_songs", 200) or 200)

    if _YEAR_ONLY_RE.match(query):
        return {
            "songs": [],
            "message": (
                f"text_match rejected: '{query}' is a metadata query (year). "
                "Use search_database with year_min/year_max instead."
            ),
        }

    if mode == "lyrics":
        return _lyrics_search_sync(query, get_songs)

    return _text_search_sync(
        query,
        tool_args.get("tempo_filter"),
        tool_args.get("energy_filter"),
        get_songs,
        steering=tool_args.get("steering"),
    )


def _scale_energy(raw) -> Optional[float]:
    if raw is None:
        return None
    return energy_to_raw(raw)


def _retry_artist_substring(do_query, artist_arg):
    logger.info(
        "search_database exact match returned 0 songs; retrying with "
        "whole-word artist match for '%s'",
        artist_arg,
    )
    result = do_query(artist_arg, fuzzy=True)
    if result.get("songs"):
        named = artist_arg if isinstance(artist_arg, str) else "' or '".join(artist_arg)
        result["message"] = (
            f"{result.get('message', '')}\n(artist relaxed to whole-word match: "
            f"author contains the word '{named}')"
        )
    return result


def _dispatch_search_database(tool_args: Dict) -> Dict:
    energy_min_raw = _scale_energy(tool_args.get("energy_min"))
    energy_max_raw = _scale_energy(tool_args.get("energy_max"))
    artist_arg = tool_args.get("artist")
    album_arg = tool_args.get("album")

    def _do_query(name, fuzzy: bool = False) -> Dict:
        return _database_genre_query_sync(
            tool_args.get("genres"),
            tool_args.get("get_songs", 200),
            tool_args.get("moods"),
            tool_args.get("tempo_min"),
            tool_args.get("tempo_max"),
            energy_min_raw,
            energy_max_raw,
            tool_args.get("key"),
            tool_args.get("scale"),
            tool_args.get("year_min"),
            tool_args.get("year_max"),
            tool_args.get("min_rating"),
            album_arg,
            name,
            other_features=tool_args.get("other_features"),
            candidate_item_ids=tool_args.get("candidate_item_ids"),
            voices=_expand_voice_spellings(tool_args.get("voices")),
            score_threshold=tool_args.get("score_threshold"),
            instrumental=tool_args.get("instrumental"),
            fuzzy_match=fuzzy,
            exclude_artists=tool_args.get("exclude_artists"),
            exclude_genres=tool_args.get("exclude_genres"),
            duration_min=tool_args.get("duration_min"),
            duration_max=tool_args.get("duration_max"),
            added_within_days=tool_args.get("added_within_days"),
        )

    result = _do_query(artist_arg, fuzzy=False)
    if not result.get("songs") and artist_arg:
        result = _retry_artist_substring(_do_query, artist_arg)
    return result


def execute_mcp_tool(tool_name: str, tool_args: Dict, ai_config: Dict) -> Dict:
    try:
        if tool_name == "seed_search":
            return _dispatch_seed_search(tool_args, ai_config)

        if tool_name == "text_match":
            return _dispatch_text_match(tool_args, ai_config)

        if tool_name == "knowledge_lookup":
            request = tool_args.get("user_request") or tool_args.get("query") or ""
            return _ai_brainstorm_sync(
                request,
                ai_config,
                tool_args.get("get_songs", 200),
                grounding_filter=tool_args.get("grounding_filter"),
                gate_filter=tool_args.get("gate_filter"),
            )

        if tool_name == "search_database":
            return _dispatch_search_database(tool_args)

        return {"error": f"Unknown tool: {tool_name}"}

    except Exception:
        logger.exception("Error executing MCP tool %s", tool_name)
        return {"error": f"Tool execution error in {tool_name}. Check the container logs."}

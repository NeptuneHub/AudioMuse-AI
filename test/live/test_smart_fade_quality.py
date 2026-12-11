# AudioMuse-AI - https://github.com/NeptuneHub/AudioMuse-AI
# Copyright (C) 2025 NeptuneHub
# SPDX-License-Identifier: AGPL-3.0-only
#
# This program is free software: you can redistribute it and/or modify it under
# the terms of the GNU Affero General Public License v3.0. See the LICENSE file
# in the project root or <https://github.com/NeptuneHub/AudioMuse-AI/blob/main/LICENSE>

"""Smart fade transitions of a running instance against a recorded baseline.

Run on demand, never in CI: without AUDIOMUSE_LIVE_URL it is skipped. Run it
once with AUDIOMUSE_LIVE_RECORD=1 while the instance runs the baseline code
(a release tag), then again once it runs the candidate; both runs send the
same requests. Songs come from AUDIOMUSE_LIVE_DATABASE_URL, read in a read-only
session: per genre (the top MusiCNN genre label) SEEDS songs by different artists
that carry a smart fade profile, each with SIMILAR similar songs from the
similarity API, ordered by the smart fade order API and mixed link by link.
No track is reused across recorded chains.
Only songs that already carry a profile are used, so the transition API never
writes to the database. transition_quality plays and measures every answer.

Main Features:
* AUDIOMUSE_LIVE_URL, _USER, _PASSWORD, _DATABASE_URL, _BASELINE (the recorded
  JSON), _RECORD, _REPORT, _SEEDS (6), _SIMILAR (5), _GENRES (a comma list to
  record only those), _SEED_SALT (repeatable seed ordering), _REQUIRED_TYPES
  (a comma list of transition types that must be measured on both versions),
  _MAX_SEEDS (optional total cap across genres), _DIAGNOSTICS (candidate server log),
  _VAD_MODEL (Silero ONNX, default model/silero_vad.onnx)
* the candidate keeps the baseline's answer keys, no internal key leaks, every
  answer passes contract_problems, and no link the baseline mixed fails
* paired one-sided Wilcoxon signed-rank tests (zero differences split) over
  the badness and each measure; the badness must improve overall (p under
  IMPROVED_P), no measure may get worse (p under WORSE_P), and every sampled
  genre and transition type must improve on average
* speed: the server's compute time (total minus fetch and backfill), paired
  per link, median ratio at most SPEED_RATIO
* the report (per genre, per type, per measure, every link) goes to
  AUDIOMUSE_LIVE_REPORT and to stdout; its grader line says the measures are
  the planner's own judge, so a candidate's gain is partly by construction
"""

import hashlib
import io
import json
import math
import os
import sys
import time

import numpy as np
import pytest

from test.live import transition_quality as quality

pytestmark = [pytest.mark.live, pytest.mark.slow]

URL = os.environ.get('AUDIOMUSE_LIVE_URL', '').rstrip('/')
DATABASE_URL = os.environ.get('AUDIOMUSE_LIVE_DATABASE_URL', '')
BASELINE = os.environ.get('AUDIOMUSE_LIVE_BASELINE', '')
RECORD = os.environ.get('AUDIOMUSE_LIVE_RECORD', '') == '1'
REPORT = os.environ.get('AUDIOMUSE_LIVE_REPORT', '')
SEEDS = int(os.environ.get('AUDIOMUSE_LIVE_SEEDS', '6'))
MAX_SEEDS = int(os.environ.get('AUDIOMUSE_LIVE_MAX_SEEDS', '0'))
DIAGNOSTICS = os.environ.get('AUDIOMUSE_LIVE_DIAGNOSTICS', '')
SIMILAR = int(os.environ.get('AUDIOMUSE_LIVE_SIMILAR', '5'))
SEED_SALT = os.environ.get('AUDIOMUSE_LIVE_SEED_SALT', '')
ONLY_GENRES = {name.strip() for name in os.environ.get('AUDIOMUSE_LIVE_GENRES', '').split(',') if name.strip()}
REQUIRED_TYPES = {name.strip() for name in os.environ.get('AUDIOMUSE_LIVE_REQUIRED_TYPES', '').split(',') if name.strip()}
VAD_MODEL = os.environ.get('AUDIOMUSE_LIVE_VAD_MODEL') or os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 'model', 'silero_vad.onnx')
GENRES = (
    'rock', 'pop', 'alternative', 'indie', 'electronic', 'dance', 'alternative rock', 'jazz', 'metal', 'chillout',
    'classic rock', 'soul', 'indie rock', 'electronica', 'folk', 'punk', 'oldies', 'blues', 'hard rock', 'ambient',
    'acoustic', 'experimental', 'Hip-Hop', 'country', 'easy listening', 'funk', 'electro', 'heavy metal',
    'Progressive rock', 'rnb', 'indie pop', 'House',
)
SPARE_SEEDS = max(24, SEEDS * 4)
MIN_SECONDS, MAX_SECONDS = 120, 600
PIECE_LIMIT = 600.0
TIMEOUT = 600
IMPROVED_P = 0.05
WORSE_P = 0.01
SPEED_RATIO = 1.10
BOOTSTRAP = 2000
TOP_KEYS = {'type', 'start', 'duration', 'middle', 'step', 'filters', 'from', 'to', 'info'}
INTERNAL_KEYS = {'beat_source', 'mix_quality', 'planner'}
GRADER = ('tasks.smart_fade_judge, the audible judge the candidate planner minimises: a candidate gain is partly '
          'by construction, a shared measure bug skews both sides alike')
INFO_KEYS = {'tempo_from', 'tempo_to', 'confidence', 'loudness_from', 'loudness_to', 'vocal_overlap',
             'end_margin_seconds', 'recovered_seconds', 'ending_recovered_seconds', 'beat_rejection',
             'selection_reason'}


def _say(text):
    print(text, file=sys.stderr, flush=True)


def _session():
    import requests

    session = requests.Session()
    user = os.environ.get('AUDIOMUSE_LIVE_USER')
    if user:
        answer = session.post(f'{URL}/auth', json={'user': user, 'password': os.environ.get('AUDIOMUSE_LIVE_PASSWORD', '')},
                              headers={'X-Requested-With': 'XMLHttpRequest'}, timeout=60)
        assert answer.status_code == 200, f'login refused: {answer.status_code}'
    return session


def _connect():
    import psycopg2

    return psycopg2.connect(DATABASE_URL, options='-c default_transaction_read_only=on')


def _top_genre(mood_vector):
    scores = {}
    for part in (mood_vector or '').split(','):
        label, _, value = part.rpartition(':')
        try:
            scores[label.strip()] = float(value)
        except ValueError:
            continue
    present = [label for label in GENRES if label in scores]
    return max(present, key=lambda label: scores[label]) if present else None


def _seeds(conn):
    from tasks.smart_fade_analysis import VERSION

    picked = {}
    with conn.cursor() as cur:
        cur.execute(
            "SELECT m.provider_track_id, s.mood_vector, s.author FROM score s "
            "JOIN track_server_map m ON m.item_id = s.item_id "
            "JOIN music_servers v ON v.server_id = m.server_id AND v.is_default "
            "WHERE s.smart_fade_analysis->>'version' = %s AND s.mood_vector IS NOT NULL "
            "AND s.duration BETWEEN %s AND %s ORDER BY md5(s.item_id || %s), s.item_id",
            (VERSION, MIN_SECONDS, MAX_SECONDS, SEED_SALT))
        for provider_id, mood_vector, artist in cur:
            genre = _top_genre(mood_vector)
            if genre is not None and len(picked.setdefault(genre, [])) < SPARE_SEEDS:
                picked[genre].append((provider_id, (artist or '').strip().casefold()))
    return picked


def _profiled(conn, provider_ids):
    from tasks.smart_fade_analysis import VERSION

    with conn.cursor() as cur:
        cur.execute(
            "SELECT m.provider_track_id FROM track_server_map m "
            "JOIN music_servers v ON v.server_id = m.server_id AND v.is_default "
            "JOIN score s ON s.item_id = m.item_id "
            "WHERE m.provider_track_id = ANY(%s) AND s.smart_fade_analysis->>'version' = %s", (list(provider_ids), VERSION))
        return {row[0] for row in cur.fetchall()}


def _chain(session, conn, seed, used):
    similar = session.get(f'{URL}/api/similar_tracks', params={'item_id': seed, 'n': max(24, SIMILAR)}, timeout=TIMEOUT)
    if similar.status_code != 200 or not isinstance(similar.json(), list):
        return None
    ids = list(dict.fromkeys(str(row['item_id']) for row in similar.json()
                            if row.get('item_id') and str(row['item_id']) != seed and str(row['item_id']) not in used))
    known = _profiled(conn, [seed] + ids)
    matches = [item for item in ids if item in known][:SIMILAR]
    if seed not in known or len(matches) < SIMILAR:
        return None
    ordered = session.post(f'{URL}/api/recording_search/smart_fade', json={'item_ids': [seed] + matches},
                           timeout=TIMEOUT)
    if ordered.status_code != 200:
        return None
    songs = ordered.json()['results']
    links = [{'from_id': a['item_id'], 'to_id': b['item_id'], 'out': a['fade_out_seconds'], 'in': b['fade_in_seconds']}
             for a, b in zip(songs, songs[1:]) if a['fade_out_seconds'] is not None and b['fade_in_seconds'] is not None]
    return {'songs': songs, 'links': links} if links else None


def _server_timing(header):
    timing = {}
    for part in (header or '').split(','):
        name, _, duration = part.strip().partition(';dur=')
        try:
            timing[name] = float(duration)
        except ValueError:
            continue
    return timing


def _transition(session, link):
    began = time.perf_counter()
    params = {name: link[name] for name in ('from_id', 'to_id', 'out', 'in')}
    if 'transitions' in link:
        params['transitions'] = link['transitions']
    response = session.get(f'{URL}/api/recording_search/transition',
                           params=params,
                           timeout=TIMEOUT)
    seconds = time.perf_counter() - began
    answer = response.json() if response.headers.get('Content-Type', '').startswith('application/json') else None
    return {'status': response.status_code, 'answer': answer if response.status_code == 200 else None,
            'seconds': round(seconds, 3), 'timing': _server_timing(response.headers.get('Server-Timing'))}


def _record(session):
    conn = _connect()
    try:
        seeds = _seeds(conn)
        chains = []
        used = set()
        pending = {genre: iter(seeds[genre]) for genre in sorted(seeds, key=str.lower)
                   if not ONLY_GENRES or genre in ONLY_GENRES}
        kept = dict.fromkeys(pending, 0)
        artists = {genre: set() for genre in pending}
        while pending and (not MAX_SEEDS or len(chains) < MAX_SEEDS):
            for genre, choices in list(pending.items()):
                if MAX_SEEDS and len(chains) == MAX_SEEDS:
                    break
                for seed, artist in choices:
                    if seed in used or (artist and artist in artists[genre]):
                        continue
                    chain = _chain(session, conn, seed, used)
                    if chain is None:
                        continue
                    for link in chain['links']:
                        link['baseline'] = _transition(session, link)
                    if not any(link['baseline']['status'] == 200 for link in chain['links']):
                        continue
                    chains.append(dict(genre=genre, seed=seed, **chain))
                    used.update(str(song['item_id']) for song in chain['songs'])
                    artists[genre].add(artist)
                    kept[genre] += 1
                    _say(f'recorded {genre} {kept[genre]}/{SEEDS}: {len(chain["links"])} links')
                    if kept[genre] == SEEDS:
                        del pending[genre]
                    break
                else:
                    del pending[genre]
    finally:
        conn.close()
    return {'recorded_at': time.strftime('%Y-%m-%dT%H:%M:%S'), 'seeds': SEEDS, 'seed_salt': SEED_SALT,
            'similar': SIMILAR, 'chains': chains}


def _piece(session, item_id, low, high):
    import soundfile

    low = max(0.0, math.floor(low))
    seconds = min(PIECE_LIMIT, math.ceil(high - low))
    response = session.get(f'{URL}/api/recording_search/play/{item_id}', params={'start': low, 'seconds': seconds},
                           timeout=TIMEOUT)
    if response.status_code != 200:
        return None
    samples, rate = soundfile.read(io.BytesIO(response.content), dtype='float32', always_2d=True)
    return quality.to_rate(samples, rate), low


def _regions(link):
    answers = [link[side]['answer'] for side in ('baseline', 'candidate') if link.get(side, {}).get('answer')]
    if not answers:
        return None
    pad = quality.PRE_SECONDS + 1.0, quality.POST_SECONDS + 1.0
    out = (min(a['start'] for a in answers) - pad[0],
           max(a['start'] + quality.travelled(a['from']['speed'], a['step']) for a in answers) + pad[1])
    entry = (min(a['to']['start'] for a in answers) - pad[0], max(a['to']['continue_from'] for a in answers) + pad[1])
    return out, entry


def _keys(answer):
    return {section: set(answer[section]) for section in ('filters', 'from', 'to', 'info')} | {'': set(answer)}


def _shape_problems(candidate, baseline):
    found = _keys(candidate)
    problems = [f'internal key {key}' for key in INTERNAL_KEYS & found['info']]
    if found[''] != TOP_KEYS:
        problems.append(f'top keys {sorted(found[""] ^ TOP_KEYS)}')
    if baseline is not None:
        known = _keys(baseline)
        for section in ('', 'filters', 'from', 'to'):
            if found[section] != known[section]:
                problems.append(f'{section or "top"} keys differ: {sorted(found[section] ^ known[section])}')
    extra = found['info'] - INFO_KEYS - INTERNAL_KEYS
    if extra:
        problems.append(f'undocumented info keys {sorted(extra)}')
    return problems


def _vad():
    import onnxruntime

    if not os.path.isfile(VAD_MODEL):
        pytest.fail(f'no Silero model at {VAD_MODEL}; set AUDIOMUSE_LIVE_VAD_MODEL')
    options = onnxruntime.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    return onnxruntime.InferenceSession(VAD_MODEL, sess_options=options, providers=['CPUExecutionProvider'])


def _compute_ms(result):
    timing = result['timing']
    if 'total' not in timing:
        return None
    return timing['total'] - timing.get('fetch', 0.0) - timing.get('backfill', 0.0)


def _measured(session, chain, vad):
    rows = []
    for link in chain['links']:
        link['candidate'] = _transition(session, link)
    for number, link in enumerate(chain['links']):
        row = {'genre': chain['genre'], 'chain': chain['seed'], 'link': number, 'from_id': link['from_id'],
               'out': link['out'], 'in': link['in'],
               'to_id': link['to_id'], 'status': {side: link[side]['status'] for side in ('baseline', 'candidate')},
               'compute_ms': {side: _compute_ms(link[side]) for side in ('baseline', 'candidate')},
               'problems': [], 'shape': []}
        candidate, baseline = link['candidate']['answer'], link['baseline']['answer']
        if candidate is not None:
            row['problems'] = quality.contract_problems(candidate)
            row['shape'] = _shape_problems(candidate, baseline)
        regions = _regions(link)
        if regions is not None and not row['problems']:
            pieces = (_piece(session, link['from_id'], *regions[0]), _piece(session, link['to_id'], *regions[1]))
            if all(piece is not None for piece in pieces):
                for side, answer in (('baseline', baseline), ('candidate', candidate)):
                    if answer is None or quality.contract_problems(answer):
                        continue
                    diagnostics = {}
                    measures = quality.measure(quality.render(answer, *pieces), vad, diagnostics=diagnostics)
                    row[side] = {'type': answer['type'], 'duration': answer['duration'], 'measures': measures,
                                 'badness': quality.badness(measures), 'entry_seconds': answer['to']['start'],
                                 **diagnostics}
        rows.append(row)
    return rows


def _wilcoxon(differences, alternative):
    from scipy.stats import wilcoxon

    values = np.asarray(differences, dtype=np.float64)
    if not np.any(values):
        return 1.0
    return float(wilcoxon(values, zero_method='zsplit', alternative=alternative).pvalue)


def _bootstrap(differences):
    values = np.asarray(differences, dtype=np.float64)
    if values.size < 2:
        return [float(values.mean()) if values.size else 0.0] * 2
    rng = np.random.default_rng(7)
    means = values[rng.integers(0, values.size, (BOOTSTRAP, values.size))].mean(axis=1)
    return [round(float(np.percentile(means, 2.5)), 4), round(float(np.percentile(means, 97.5)), 4)]


def _summary(pairs, key):
    before = np.array([key(row['baseline']) for row in pairs], dtype=np.float64)
    after = np.array([key(row['candidate']) for row in pairs], dtype=np.float64)
    change = after - before
    return {
        'n': int(change.size), 'baseline_mean': round(float(before.mean()), 4) if change.size else None,
        'candidate_mean': round(float(after.mean()), 4) if change.size else None,
        'change_mean': round(float(change.mean()), 4) if change.size else 0.0, 'change_ci95': _bootstrap(change),
        'better': int(np.count_nonzero(change < -1e-6)), 'worse': int(np.count_nonzero(change > 1e-6)),
        'same': int(np.count_nonzero(np.abs(change) <= 1e-6)),
        'p_better': round(_wilcoxon(change, 'less'), 6) if change.size else 1.0,
        'p_worse': round(_wilcoxon(change, 'greater'), 6) if change.size else 1.0,
    }


def _grouped(pairs, name):
    groups = {}
    for row in pairs:
        groups.setdefault(name(row), []).append(row)
    return {group: _summary(rows, lambda side: side['badness']) for group, rows in sorted(groups.items())}


def _speed(rows):
    ratios = [row['compute_ms']['candidate'] / row['compute_ms']['baseline'] for row in rows
              if row['compute_ms']['baseline'] and row['compute_ms']['candidate']]
    before = [row['compute_ms']['baseline'] for row in rows if row['compute_ms']['baseline']]
    after = [row['compute_ms']['candidate'] for row in rows if row['compute_ms']['candidate']]
    return {
        'n': len(ratios), 'median_ratio': round(float(np.median(ratios)), 4) if ratios else None,
        'baseline_median_ms': round(float(np.median(before)), 1) if before else None,
        'candidate_median_ms': round(float(np.median(after)), 1) if after else None,
        'baseline_p90_ms': round(float(np.percentile(before, 90)), 1) if before else None,
        'candidate_p90_ms': round(float(np.percentile(after, 90)), 1) if after else None,
    }


def _report(rows):
    pairs = [row for row in rows if 'baseline' in row and 'candidate' in row]
    return {
        'links': len(rows), 'measured': len(pairs), 'grader': GRADER,
        'overall': _summary(pairs, lambda side: side['badness']),
        'measures': {name: _summary(pairs, lambda side, name=name: side['measures'][name]) for name in quality.MEASURES},
        'genres': _grouped(pairs, lambda row: row['genre']),
        'seed_chains': _grouped(pairs, lambda row: f'{row["genre"]}/{row["chain"]}'),
        'candidate_types': _grouped(pairs, lambda row: row['candidate']['type']),
        'baseline_types': _grouped(pairs, lambda row: row['baseline']['type']),
        'type_changes': _type_changes(pairs),
        'speed': _speed(rows),
        'regressions': [_regression(row) for row in pairs if row['candidate']['badness'] > row['baseline']['badness']],
        'rows': rows,
    }


def _regression(row):
    before, after = row['baseline'], row['candidate']
    regression = {key: row.get(key) for key in ('genre', 'from_id', 'to_id', 'out', 'in')}
    regression['change'] = round(after['badness'] - before['badness'], 4)
    for side, result in (('baseline', before), ('candidate', after)):
        regression[side] = {key: result[key] for key in ('entry_seconds', 'vocal_cuts') if key in result}
    if 'detector' in row:
        regression['detector'] = row['detector']
    return regression


def _add_detector_evidence(rows, path):
    found = {}
    with open(path, encoding='utf-8') as handle:
        for line in handle:
            _, marker, payload = line.partition('Smart fade transition diagnostics: ')
            if not marker:
                continue
            data = json.loads(payload)
            if 'link' in data:
                found[tuple(data['link'])] = data.get('planner', {})
    for row in rows:
        cuts = row.get('candidate', {}).get('vocal_cuts', {})
        details = found.get(tuple(row[key] for key in ('from_id', 'to_id', 'out', 'in')), {})
        spans = details.get('voice_spans', {})
        if cuts:
            row['detector'] = {
                deck: None if spans.get(deck) is None else any(
                    begin <= cut['source_seconds'] < end for begin, end in spans[deck])
                for deck, cut in cuts.items()
            }
        if 'beat_clash_s' in details:
            row['estimated_beat_clash_s'] = details['beat_clash_s']


def _type_changes(pairs):
    changes = {}
    for row in pairs:
        key = f'{row["baseline"]["type"]} -> {row["candidate"]["type"]}'
        changes[key] = changes.get(key, 0) + 1
    return dict(sorted(changes.items(), key=lambda item: -item[1]))


def _print(report):
    def line(name, summary):
        return (f'{name:<28} n={summary["n"]:<4} base={summary["baseline_mean"]} cand={summary["candidate_mean"]} '
                f'change={summary["change_mean"]:+} ci95={summary["change_ci95"]} better={summary["better"]} '
                f'worse={summary["worse"]} same={summary["same"]} p_better={summary["p_better"]} '
                f'p_worse={summary["p_worse"]}')

    _say(f'measured {report["measured"]} of {report["links"]} links')
    _say(f'-- grader {report["grader"]}')
    _say(line('BADNESS overall', report['overall']))
    for title in ('measures', 'genres', 'candidate_types', 'baseline_types'):
        _say(f'-- {title}')
        for name, summary in report[title].items():
            _say(line(str(name), summary))
    _say(f'-- type changes {report["type_changes"]}')
    _say(f'-- speed {report["speed"]}')


@pytest.mark.skipif(not URL, reason='AUDIOMUSE_LIVE_URL is not set')
def test_smart_fade_transitions_beat_the_baseline():
    assert BASELINE, 'AUDIOMUSE_LIVE_BASELINE must name the recorded JSON'
    session = _session()
    if RECORD:
        assert DATABASE_URL, 'AUDIOMUSE_LIVE_DATABASE_URL is needed to pick the songs'
        recorded = _record(session)
        with open(BASELINE, 'w', encoding='utf-8') as handle:
            json.dump(recorded, handle)
        pytest.skip(f'recorded {sum(len(chain["links"]) for chain in recorded["chains"])} links '
                    f'of {len(recorded["chains"])} chains into {BASELINE}')
    with open(BASELINE, encoding='utf-8') as handle:
        baseline = json.load(handle)
    vad = _vad()
    rows = []
    for number, chain in enumerate(baseline['chains'], 1):
        rows += _measured(session, chain, vad)
        _say(f'measured chain {number}/{len(baseline["chains"])} ({chain["genre"]})')
    if DIAGNOSTICS:
        _add_detector_evidence(rows, DIAGNOSTICS)
    report = _report(rows)
    report['baseline_digest'] = hashlib.sha256(json.dumps(baseline['chains'], sort_keys=True).encode()).hexdigest()[:16]
    if REPORT:
        with open(REPORT, 'w', encoding='utf-8') as handle:
            json.dump(report, handle, indent=1)
    _print(report)
    broken = [(row['from_id'], row['to_id'], row['problems'] + row['shape']) for row in rows if row['problems'] or row['shape']]
    assert not broken, f'answers that break the contract: {broken[:10]}'
    lost = [(row['from_id'], row['to_id'], row['status']) for row in rows
            if row['status']['baseline'] == 200 and row['status']['candidate'] != 200]
    assert not lost, f'links the baseline mixed and the candidate did not: {lost}'
    unmeasured = [row for row in rows if row['status']['baseline'] == row['status']['candidate'] == 200
                  and ('baseline' not in row or 'candidate' not in row)]
    assert not unmeasured, f'{len(unmeasured)} successful pairs could not be measured'
    overall = report['overall']
    assert overall['n'] and overall['change_mean'] < 0 and overall['p_better'] < IMPROVED_P, (
        f'the transitions are not better overall: {overall}')
    worse = {name: summary for name, summary in report['measures'].items() if summary['p_worse'] < WORSE_P}
    assert not worse, f'measures that got worse: {worse}'
    groups = {f'{title}:{name}': summary for title in ('genres', 'baseline_types', 'candidate_types')
              for name, summary in report[title].items() if summary['change_mean'] >= 0.0}
    assert not groups, f'groups without an average improvement: {groups}'
    missing = {title: sorted(REQUIRED_TYPES - report[title].keys()) for title in ('baseline_types', 'candidate_types')}
    assert not any(missing.values()), f'required transition types without measurements: {missing}'
    speed = report['speed']
    assert speed['median_ratio'] is not None and speed['median_ratio'] <= SPEED_RATIO, f'the API got slower: {speed}'

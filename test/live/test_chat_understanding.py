# AudioMuse-AI - https://github.com/NeptuneHub/AudioMuse-AI
# Copyright (C) 2025 NeptuneHub
# SPDX-License-Identifier: AGPL-3.0-only
#
# This program is free software: you can redistribute it and/or modify it under
# the terms of the GNU Affero General Public License v3.0. See the LICENSE file
# in the project root or <https://github.com/NeptuneHub/AudioMuse-AI/blob/main/LICENSE>

"""Does the chat understand the request, against a recorded baseline.

Run on demand, never in CI: without AUDIOMUSE_LIVE_DATABASE_URL,
AUDIOMUSE_LIVE_AI_URL and AUDIOMUSE_LIVE_AI_MODELS it is skipped. Every run is
compared with chat_answers.json, the answers recorded last; a change that stays
is recorded again with AUDIOMUSE_LIVE_RECORD=1. All runs send the same requests
with the same names. chat_bench holds the judge. A request the chat gets wrong
becomes a new line in chat_requests.json, and a change stays only when no kind of
request gets worse on any of the models.

Main Features:
* _DATABASE_URL (a library to take names from, only read), _AI_URL, _AI_PROVIDER
  (OLLAMA), _AI_MODELS (comma list), _BASELINE (another recorded JSON), _RECORD,
  _SETS (comma list of request sets), _NAME_SALT (other names), _REPEATS (1),
  _WORKERS (2 requests at the same time), all after AUDIOMUSE_LIVE
* sets 1 to 4 shaped the form, 5 and 6 came after it, 7 holds small targeted ones,
  8 was written when the form was finished and tried once, 9 joins a name with a
  sound or a topic and has titles that are also the name of an album, 10 has titles
  that read like part of the sentence, 11 a title with another artist and a topic
  that comes first
* a request is right when its plan has every wanted fact; limits nobody asked for
  are counted apart
* the report goes to stderr; the recorded file keeps the placeholders, never a
  name, and test/unit/test_request_form.py replays its answers without any AI
* fails when a kind of request has fewer right answers than the baseline
"""

import datetime
import json
import os
import statistics
import sys
from concurrent.futures import ThreadPoolExecutor

import pytest

from test.live import chat_bench as bench

pytestmark = [pytest.mark.live, pytest.mark.slow]


def _setting(name, default=''):
    return os.environ.get(f'AUDIOMUSE_LIVE_{name}', default)


DATABASE_URL = _setting('DATABASE_URL')
AI_URL = _setting('AI_URL')
PROVIDER = _setting('AI_PROVIDER', 'OLLAMA')
MODELS = [name.strip() for name in _setting('AI_MODELS').split(',') if name.strip()]
BASELINE = _setting('BASELINE', bench.ANSWERS)
RECORD = _setting('RECORD') == '1'
SETS = {int(number) for number in _setting('SETS').split(',') if number.strip()}
NAME_SALT = _setting('NAME_SALT')
REPEATS = int(_setting('REPEATS', '1'))
WORKERS = int(_setting('WORKERS', '2'))
KNOWN = {request['ask']: request for request in bench.load_requests()}


def _say(text):
    print(text, file=sys.stderr, flush=True)


def _run(model):
    requests = bench.load_requests(SETS)
    names = bench.library_names(DATABASE_URL, len(bench.load_requests()), NAME_SALT)
    public_words = bench.public_words()

    def once(request):
        own = names[request['number']]
        text = bench.fill(request['ask'], own)
        answer = bench.ask(text, PROVIDER, model)
        missed, invented = bench.judge(bench.fill(request['want'], own), answer['facts'])
        form = answer['form'] and bench.without_names(answer['form'], request['ask'], own, public_words)
        return {**request, **answer, 'text': text, 'missed': missed, 'invented': invented, 'form': form}

    with bench.chat(DATABASE_URL, AI_URL), ThreadPoolExecutor(WORKERS) as pool:
        return list(pool.map(once, [request for request in requests for _ in range(REPEATS)]))


def _shares(results):
    shares = {}
    for result in results:
        entry = shares.setdefault(result['ask'], {'right': 0.0, 'day': datetime.date.today().isoformat()})
        entry['right'] += (not result['missed']) / REPEATS
        if result['form']:
            entry['form'] = result['form']
    return shares


def _totals(shares, field, asks):
    totals = {}
    for ask in asks:
        group = KNOWN[ask][field]
        right, count = totals.get(group, (0.0, 0))
        totals[group] = (right + shares[ask]['right'], count + 1)
    return totals


def _line(totals):
    return '  '.join(f'{name}: {right:g}/{count}' for name, (right, count) in sorted(totals.items(), key=str))


def _report(model, results, shares):
    right = sum(entry['right'] for entry in shares.values())
    _say(f'\n{model}: {right:g} of {len(shares)} right, limits nobody asked for in '
         f"{sum(bool(r['invented']) for r in results)} answers, "
         f"{statistics.median(r['seconds'] for r in results):.1f} s for a request in the middle, "
         f"no answer from the AI for {sum(not r['answered'] for r in results)}")
    _say(f"  by set   {_line(_totals(shares, 'set', shares))}")
    _say(f"  by kind  {_line(_totals(shares, 'kind', shares))}")
    for result in results:
        if result['missed'] or result['invented']:
            _say(f"  {'WRONG' if result['missed'] else 'right'} [{result['kind']}] {result['text']}\n"
                 f"        missed {json.dumps(result['missed'], ensure_ascii=False)}"
                 f"{' invented ' + ', '.join(result['invented']) if result['invented'] else ''}\n"
                 f"        plan {json.dumps(result['facts'], ensure_ascii=False, default=str)[:400]}")
            for line in result['log']:
                if line.strip().startswith('form:'):
                    _say(f'        {line.strip()}')


def _recorded():
    if not os.path.exists(BASELINE):
        return {}
    with open(BASELINE, encoding='utf-8') as handle:
        return json.load(handle)


def _record(recorded):
    models = []
    for model, shares in recorded.items():
        lines = [f'  {json.dumps(ask)}: {json.dumps(shares[ask])}' for ask in KNOWN if ask in shares]
        models.append(f' {json.dumps(model)}: {{\n' + ',\n'.join(lines) + '\n }')
    with open(BASELINE, 'w', encoding='utf-8', newline='\n') as handle:
        handle.write('{\n' + ',\n'.join(models) + '\n}\n')


@pytest.mark.skipif(not (DATABASE_URL and AI_URL and MODELS), reason='needs a library, an AI server and a model')
@pytest.mark.parametrize('model', MODELS or ['none'])
def test_no_kind_of_request_is_understood_worse(model):
    results = _run(model)
    shares = _shares(results)
    _report(model, results, shares)
    baseline = _recorded()
    if RECORD:
        _record({**baseline, model: {**baseline.get(model, {}), **shares}})
        _say(f"  recorded, {sum('form' in entry for entry in shares.values())} of them with the answer of the model")
        return
    assert all(result['answered'] for result in results), 'the AI server did not answer every request'
    before = baseline.get(model, {})
    common = shares.keys() & before.keys()
    if not common:
        return
    then, now = (_totals(run, 'kind', common) for run in (before, shares))
    _say(f"  baseline {sum(before[ask]['right'] for ask in common):g}, "
         f"now {sum(shares[ask]['right'] for ask in common):g} of {len(common)}")
    for title, sign in (('better', 1), ('worse', -1)):
        for ask in sorted(common):
            if (shares[ask]['right'] - before[ask]['right']) * sign > 0:
                _say(f"  {title} [{KNOWN[ask]['kind']}] {ask}")
    worse = {kind: f'{then[kind][0]:g} -> {now[kind][0]:g}' for kind in then if now[kind][0] < then[kind][0]}
    assert not worse, f'these kinds of request are understood worse than before: {worse}'

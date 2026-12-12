# AudioMuse-AI - https://github.com/NeptuneHub/AudioMuse-AI
# Copyright (C) 2025 NeptuneHub
# SPDX-License-Identifier: AGPL-3.0-only
#
# This program is free software: you can redistribute it and/or modify it under
# the terms of the GNU Affero General Public License v3.0. See the LICENSE file
# in the project root or <https://github.com/NeptuneHub/AudioMuse-AI/blob/main/LICENSE>

"""The Smart Fade helper process: one shared child, ended when idle.

A small stand-in child speaks the helper's line protocol over real pipes, so
the Flask side is tested with real processes and real timing, without loading
any model.

Main Features:
* Concurrent transitions share one helper and each gets its own answer
* warm() starts the helper ahead, the next transition uses it, and a warm
  helper nobody uses ends after the idle window
* The helper ends after the idle window and the next transition starts a new one
* A transition in flight keeps the helper alive past the idle window
* A crashed helper fails only its transition; no room is a ValueError
* A config refresh retires the free helper; the next one reads the new settings
* The child answers each line: the answer, no room, or a failure, by id, and
  returns its freed heap only after the last answer in flight
* The child ends itself when its parent is gone, or after the orphan window
* The command is the module, or the frozen app with its flag
"""

import io
import json
import os
import sys
import threading
import time

import pytest
from flask import Flask

import config
from tasks import smart_fade_process as process

FAKE_HELPER = r'''
import json, os, sys, threading, time
out = os.fdopen(os.dup(1), 'wb')
lock = threading.Lock()


def answer(job):
    if job.get('crash'):
        os._exit(3)
    time.sleep(job.get('sleep', 0))
    if job.get('room'):
        reply = {'id': job['id'], 'error': 'room'}
    else:
        reply = {'id': job['id'], 'answer': {'pid': os.getpid(), 'tag': job.get('tag')}, 'timings': {'mix': 1.5}}
    with lock:
        out.write(json.dumps(reply).encode() + b'\n')
        out.flush()


for line in sys.stdin.buffer:
    threading.Thread(target=answer, args=(json.loads(line),), daemon=True).start()
os._exit(0)
'''


def _until(check, seconds=15):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if check():
            return True
        time.sleep(0.05)
    return False


@pytest.fixture
def helper(monkeypatch):
    monkeypatch.setattr(process, '_command', lambda: ([sys.executable, '-c', FAKE_HELPER], None))
    monkeypatch.setattr(config, 'SMART_FADE_IDLE_SECONDS', 60)
    yield process
    with process._timer.lock():
        current = process._state['helper']
        if current is not None:
            process._end(current)
        leaving = process._state['leaving']
    if leaving is not None:
        process._gone(leaving)


def _live():
    with process._timer.lock():
        current = process._state['helper']
        return None if current is None else current.process


def test_concurrent_transitions_share_one_helper_and_each_gets_its_own_answer(helper):
    answers = {}

    def ask(tag, sleep):
        answers[tag] = helper.transition({'tag': tag, 'sleep': sleep})

    threads = [threading.Thread(target=ask, args=(tag, sleep)) for tag, sleep in (('a', 0.6), ('b', 0.3), ('c', 0.0))]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(20)
    assert {tag: answer['tag'] for tag, (answer, _timings) in answers.items()} == {'a': 'a', 'b': 'b', 'c': 'c'}
    assert len({answer['pid'] for answer, _timings in answers.values()}) == 1
    assert answers['a'][1] == {'mix': 1.5}


def test_warm_starts_the_helper_ahead_and_the_next_transition_uses_it(helper):
    assert helper.warm() == {'warming': True, 'expiry_seconds': 60}
    child = _live()
    assert child is not None and child.poll() is None
    helper.warm()
    assert _live() is child
    answer, _timings = helper.transition({'tag': 'after'})
    assert answer['tag'] == 'after' and _live() is child


def test_a_warm_helper_nobody_uses_ends_after_the_idle_window(helper, monkeypatch):
    monkeypatch.setattr(config, 'SMART_FADE_IDLE_SECONDS', 1)
    helper.warm()
    child = _live()
    assert child is not None
    assert _until(lambda: child.poll() is not None and _live() is None)


def test_the_helper_ends_after_the_idle_window_and_the_next_transition_starts_a_new_one(helper, monkeypatch):
    monkeypatch.setattr(config, 'SMART_FADE_IDLE_SECONDS', 1)
    first, _timings = helper.transition({})
    child = _live()
    assert child is not None
    assert _until(lambda: child.poll() is not None and _live() is None)
    second, _timings = helper.transition({})
    assert second['pid'] != first['pid']


def test_a_transition_in_flight_keeps_the_helper_alive_past_the_idle_window(helper, monkeypatch):
    monkeypatch.setattr(config, 'SMART_FADE_IDLE_SECONDS', 1)
    answer, _timings = helper.transition({'sleep': 2.5, 'tag': 'long'})
    assert answer['tag'] == 'long'


def test_a_crashed_helper_fails_only_its_transition_and_the_next_one_starts_fresh(helper):
    first, _timings = helper.transition({})
    with pytest.raises(process.HelperFailed):
        helper.transition({'crash': True})
    second, _timings = helper.transition({})
    assert second['pid'] != first['pid']


def test_no_room_comes_back_as_a_value_error(helper):
    with pytest.raises(ValueError):
        helper.transition({'room': True})


def test_a_config_refresh_retires_the_free_helper(helper, monkeypatch):
    first, _timings = helper.transition({})
    child = _live()
    monkeypatch.setattr(config, 'refresh_config', lambda: None)
    second, _timings = helper.transition({})
    assert second['pid'] != first['pid']
    assert child.poll() is not None


def _child_answers(monkeypatch, compute, in_flight=1, trims=None):
    monkeypatch.setattr(process, 'compute', compute)
    monkeypatch.setattr(process, 'release_memory_to_os', lambda full_gc=True: (trims if trims is not None else []).append(full_gc))
    reply = io.BytesIO()
    busy = {'lock': threading.Lock(), 'count': in_flight, 'last': 0.0}
    process._answer(Flask(__name__), json.dumps({'id': 7}).encode() + b'\n', reply, busy)
    assert busy['count'] == in_flight - 1
    return json.loads(reply.getvalue())


def test_the_child_returns_its_freed_heap_only_after_the_last_answer_in_flight(monkeypatch):
    trims = []
    _child_answers(monkeypatch, lambda job: ({'type': 'crossfade'}, {}), in_flight=2, trims=trims)
    assert trims == []
    _child_answers(monkeypatch, lambda job: ({'type': 'crossfade'}, {}), in_flight=1, trims=trims)
    assert trims == [False]


def test_the_child_answers_with_the_transition_and_its_timings(monkeypatch):
    assert _child_answers(monkeypatch, lambda job: ({'type': 'crossfade'}, {'mix': 2.0})) == {
        'id': 7, 'answer': {'type': 'crossfade'}, 'timings': {'mix': 2.0}}


def test_the_child_answers_no_room_for_a_value_error(monkeypatch):
    def no_room(job):
        raise ValueError('no room')

    assert _child_answers(monkeypatch, no_room) == {'id': 7, 'error': process.ERROR_ROOM}


def test_the_child_answers_a_failure_for_any_other_error(monkeypatch):
    def broken(job):
        raise RuntimeError('broken')

    assert _child_answers(monkeypatch, broken) == {'id': 7, 'error': process.ERROR_FAILED}


class _Exited(Exception):
    pass


def _exit_code(code):
    raise _Exited(code)


def test_the_child_ends_itself_when_its_parent_is_gone(monkeypatch):
    monkeypatch.setattr(process, 'GUARD_SECONDS', 0)
    monkeypatch.setattr(process.os, 'getppid', lambda: 1)
    monkeypatch.setattr(process.os, '_exit', _exit_code)
    busy = {'lock': threading.Lock(), 'count': 1, 'last': time.monotonic()}
    with pytest.raises(_Exited):
        process._guard(busy, 4242)


def test_the_child_ends_itself_after_the_orphan_window_only_when_free(monkeypatch):
    monkeypatch.setattr(process, 'GUARD_SECONDS', 0)
    monkeypatch.setattr(process.os, '_exit', _exit_code)
    busy = {'lock': threading.Lock(), 'count': 0, 'last': time.monotonic() - process.ORPHAN_SECONDS - 3600}
    with pytest.raises(_Exited):
        process._guard(busy, os.getppid())


def test_the_child_command_is_the_module_or_the_frozen_app_with_its_flag(monkeypatch):
    command, cwd = process._command()
    assert command == [sys.executable, '-m', 'tasks.smart_fade_process']
    assert os.path.isdir(cwd)
    monkeypatch.setattr(sys, 'frozen', True, raising=False)
    assert process._command() == ([sys.executable, process.CHILD_FLAG], None)

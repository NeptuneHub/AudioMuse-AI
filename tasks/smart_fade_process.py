# AudioMuse-AI - https://github.com/NeptuneHub/AudioMuse-AI
# Copyright (C) 2025 NeptuneHub
# SPDX-License-Identifier: AGPL-3.0-only
#
# This program is free software: you can redistribute it and/or modify it under
# the terms of the GNU Affero General Public License v3.0. See the LICENSE file
# in the project root or <https://github.com/NeptuneHub/AudioMuse-AI/blob/main/LICENSE>

"""Smart Fade transitions in one helper process that Flask starts when needed.

The transition route keeps the request checks, the downloads and the answer.
Everything that measures audio (beat grid, levels, voice checks, the audible
judge) runs in a child process that Flask starts on the first transition and
ends SMART_FADE_IDLE_SECONDS after the last one. The memory the judge's threads
free stays inside the process that used it; ending the process gives all of it
back, so an idle Flask holds no Smart Fade model, measurement or freed heap.

Main Features:
* One helper at a time: concurrent transitions share it, each on its own thread
  there, so two players never double the memory. A new helper starts only after
  the previous one is gone
* Started like the FLAC child (python -m tasks.smart_fade_process, or the frozen
  app with CHILD_FLAG), never forked, so Linux, macOS and Windows run the same
  code. It warms its models once, then reads one JSON line per transition on
  stdin and answers one JSON line on its original stdout (stdout is pointed at
  stderr first, so a stray print cannot corrupt an answer). Its log is a pipe
  Flask relays to its own stderr, the container or launcher log
* Flask owns the idle timer (tasks.idle_unload): sending a transition and
  ending the helper take the same lock, and a helper with a transition in
  flight is never ended. Ending closes the helper's stdin
* The helper ends at the end of its stdin, so it never outlives Flask (killed,
  restarted or crashed, the system closes the pipe on every platform); on Linux
  and macOS also when its parent changes (Flask died while some other process
  held the pipe), and after ORPHAN_SECONDS without a transition as a last guard
* warm() starts the helper ahead of the first transition (the pages with the
  Smart fade checkbox call it on load) and restarts its idle timer
* After each answer with no other transition in flight the helper returns its
  freed heap to the OS, so between transitions it holds its models, not the
  judge's peak
* A config refresh in Flask retires the helper at the next transition that
  finds it free; the new one reads the new settings
* A helper that dies fails only the transitions it held; the next transition
  starts a new one. The measurements it saved stay in the database
* compute() is the transition itself, the same code inside or outside the helper
"""

import contextlib
import ctypes
import itertools
import json
import logging
import os
import subprocess  # nosec B404
import sys
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor, wait
from time import perf_counter

import config
from tasks.idle_unload import IdleUnloadTimer
from tasks.memory_utils import release_memory_to_os

logger = logging.getLogger(__name__)

CHILD_FLAG = '--smart-fade'
ORPHAN_SECONDS = 3600
GUARD_SECONDS = 5
ANSWER_SECONDS = 600
EXIT_WAIT_SECONDS = 10
ERROR_ROOM = 'room'
ERROR_FAILED = 'failed'
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_SEM_FAILCRITICALERRORS = 0x0001
_SEM_NOGPFAULTERRORBOX = 0x0002

_timer = IdleUnloadTimer()
_numbers = itertools.count(1)
_state = {'helper': None, 'leaving': None, 'config': None}


class HelperFailed(RuntimeError):
    pass


class _Helper:
    def __init__(self, process):
        self.process = process
        self.pending = {}
        self.ending = False


def _idle_seconds():
    return max(1, int(config.SMART_FADE_IDLE_SECONDS))


def _command():
    if getattr(sys, 'frozen', False):
        return [sys.executable, CHILD_FLAG], None
    return [sys.executable, '-m', __name__], _PROJECT_ROOT


def _gone(process):
    try:
        process.wait(timeout=EXIT_WAIT_SECONDS)
    except subprocess.TimeoutExpired:
        logger.warning('The Smart Fade helper process %s did not end in %s s; killing it', process.pid, EXIT_WAIT_SECONDS)
        process.kill()
        process.wait()


def _start():
    leaving = _state['leaving']
    if leaving is not None:
        _gone(leaving)
        _state['leaving'] = None
    command, cwd = _command()
    process = subprocess.Popen(  # nosec B603
        command, cwd=cwd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0),
    )
    helper = _Helper(process)
    threading.Thread(target=_relay_log, args=(process.stderr,), name='smart-fade-log', daemon=True).start()
    threading.Thread(target=_read, args=(helper,), name='smart-fade-answers', daemon=True).start()
    _state['helper'] = helper
    _state['config'] = config.refresh_config
    logger.info('Started the Smart Fade helper process %s; it ends %s s after the last transition',
                process.pid, _idle_seconds())
    return helper


def _end(helper):
    helper.ending = True
    if _state['helper'] is helper:
        _state['helper'] = None
    _state['leaving'] = helper.process
    with contextlib.suppress(OSError, ValueError):
        helper.process.stdin.close()


def _current():
    helper = _state['helper']
    if helper is not None and helper.process.poll() is not None:
        helper = None
    if helper is not None and _state['config'] is not config.refresh_config and not helper.pending:
        logger.info('The settings changed; ending the Smart Fade helper process %s to start one that reads them',
                    helper.process.pid)
        _end(helper)
        helper = None
    return helper or _start()


def _stop_idle():
    helper = _state['helper']
    if helper is None:
        return
    if helper.pending:
        _timer.arm(_idle_seconds(), _stop_idle)
        return
    logger.info('No transition for %s s; ending the Smart Fade helper process %s to free its memory',
                _idle_seconds(), helper.process.pid)
    _end(helper)


def _relay_log(stream):
    with stream:
        for line in stream:
            target = sys.stderr
            if target is None:
                continue
            with contextlib.suppress(OSError, ValueError):
                target.write(line.decode('utf-8', 'replace'))
                target.flush()


def _read(helper):
    try:
        for line in helper.process.stdout:
            try:
                reply = json.loads(line)
            except ValueError:
                logger.exception('The Smart Fade helper process sent a line that is not an answer')
                continue
            with _timer.lock():
                future = helper.pending.pop(reply.get('id'), None)
            if future is not None:
                future.set_result(reply)
    finally:
        code = helper.process.wait()
        helper.process.stdout.close()
        with _timer.lock():
            if _state['helper'] is helper:
                _state['helper'] = None
            if _state['leaving'] is helper.process:
                _state['leaving'] = None
            lost = list(helper.pending.values())
            helper.pending.clear()
        for future in lost:
            future.set_result(None)
        if lost or not helper.ending:
            logger.error('The Smart Fade helper process %s ended (exit code %s) with %d transitions unanswered',
                         helper.process.pid, code, len(lost))
        else:
            logger.info('The Smart Fade helper process %s ended', helper.process.pid)


def warm():
    with _timer.lock():
        _current()
        _timer.arm(_idle_seconds(), _stop_idle)
    return {'warming': True, 'expiry_seconds': _idle_seconds()}


def transition(job):
    with _timer.lock():
        helper = _current()
        number = next(_numbers)
        future = helper.pending[number] = Future()
        _timer.arm(_idle_seconds(), _stop_idle)
        try:
            helper.process.stdin.write(json.dumps(dict(job, id=number)).encode('utf-8') + b'\n')
            helper.process.stdin.flush()
        except (OSError, ValueError) as exc:
            helper.pending.pop(number, None)
            raise HelperFailed('The Smart Fade helper process did not take the transition') from exc
    if not wait([future], timeout=ANSWER_SECONDS).done:
        with _timer.lock():
            helper.pending.pop(number, None)
        raise HelperFailed(f'The Smart Fade helper process did not answer in {ANSWER_SECONDS} s')
    with _timer.lock():
        _timer.arm(_idle_seconds(), _stop_idle)
    reply = future.result()
    if reply is None:
        raise HelperFailed('The Smart Fade helper process ended before it answered')
    if reply.get('error') == ERROR_ROOM:
        raise ValueError('These two songs have no audible room for a crossfade at these points.')
    if 'answer' not in reply:
        raise HelperFailed('The Smart Fade helper process could not make the transition')
    return reply['answer'], reply['timings']


def _planned_without_lock(paths, out_seconds, in_seconds, lost, *, assess=False, hear=None, **options):
    from tasks.smart_fade_mix import plan_transition
    from tasks.smart_fade_voice import clear_voice

    logger.info('Smart fade: the voice check dropped the beat lock, planning the pair again without one')
    try:
        plan = plan_transition(paths[0], out_seconds, paths[1], in_seconds, lock=False, **options)
        plan['requested_end'] = out_seconds
        voice_options = {'assess': True} if assess else {}
        return dict(clear_voice(paths[0], paths[1], plan, hear=hear, **voice_options),
                    beat_rejection=lost.get('beat_rejection', 'audible_cue'))
    except ValueError:
        logger.warning('Smart fade: the pair has no plan without a lock, keeping the crossfade at the beat cues')
        return lost


def compute(job):
    from tasks.smart_fade_analysis import available, backfill, stored
    from tasks.smart_fade_cache import transition_measurements
    from tasks.smart_fade_judge import best
    from tasks.smart_fade_levels import crossfade_plan, prepare_song, transition as mixed
    from tasks.audio_open_lock import serialize_opens
    from tasks.smart_fade_mix import plan_transition, release, switched_on
    from tasks.smart_fade_voice import clear_voice, reader

    serialize_opens()
    paths, ids = job['paths'], job['ids']
    out_seconds, in_seconds = job['out'], job['in']
    styles = job.get('styles')
    switches = contextlib.nullcontext() if styles is None else switched_on(set(styles))
    timings = {}
    fetched = perf_counter()
    try:
        profiles = stored(ids)
        missing = {item_id: path for item_id, path in zip(ids, paths) if item_id not in profiles}
        if missing and available():
            profiles.update(backfill(missing))
            timings['backfill'] = (perf_counter() - fetched) * 1000.0
            fetched = perf_counter()
        analysis = tuple(profiles.get(item_id) for item_id in ids)
        covered = (all(analysis) and out_seconds <= analysis[0]['seconds'] + 0.1
                   and in_seconds < analysis[1]['seconds'])
        options = {'analysis': analysis} if covered else {}
        assess = {'assess': True} if covered and config.SMART_FADE_DJUSTIFY else {}
        with transition_measurements(zip(ids, paths)), switches, ThreadPoolExecutor(
            max_workers=2, thread_name_prefix='smart-fade-levels'
        ) as pool:
            measured = [pool.submit(prepare_song, path) for path in paths]
            try:
                plan = plan_transition(paths[0], out_seconds, paths[1], in_seconds, **options)
            except ValueError as err:
                plan = crossfade_plan(paths[0], out_seconds, paths[1], in_seconds, getattr(err, 'fade_seconds', None))
                plan['beat_rejection'] = 'no_beat_grid'
            plan['requested_end'] = out_seconds
            planned = perf_counter()
            timings['plan'] = (planned - fetched) * 1000.0
            locked = plan.get('style', 'fade') != 'fade'
            hear = reader()
            plan = clear_voice(paths[0], paths[1], plan, hear=hear, **assess)
            if locked and plan.get('style') == 'fade':
                plan = _planned_without_lock(paths, out_seconds, in_seconds, plan, assess=bool(assess),
                                             hear=hear, **options)
            voiced = perf_counter()
            timings['voice'] = (voiced - planned) * 1000.0
            prepared = [future.result() for future in measured]
            measured_at = perf_counter()
            timings['level_wait'] = (measured_at - voiced) * 1000.0
            if assess:
                from tasks.smart_fade_planner import choose_transition

                answer = choose_transition(paths, plan, prepared, analysis, hear=hear)
            else:
                answer, _heard = best(paths, [mixed(paths[0], paths[1], plan, prepared=prepared)])
            timings['mix'] = (perf_counter() - measured_at) * 1000.0
    finally:
        release(paths)
    return answer, timings


def _disable_crash_dialog():
    if sys.platform == 'win32':
        ctypes.windll.kernel32.SetErrorMode(_SEM_FAILCRITICALERRORS | _SEM_NOGPFAULTERRORBOX)


def _outcome(app, job):
    from database import close_db

    try:
        with app.app_context():
            try:
                answer, timings = compute(job)
            finally:
                close_db()
    except ValueError:
        return {'id': job['id'], 'error': ERROR_ROOM}
    return {'id': job['id'], 'answer': answer, 'timings': timings}


def _answer(app, line, reply, busy):
    number = None
    try:
        job = json.loads(line)
        number = job['id']
        message = json.dumps(_outcome(app, job))
    except Exception:
        logger.exception('Smart fade transition failed')
        message = json.dumps({'id': number, 'error': ERROR_FAILED})
    with busy['lock']:
        with contextlib.suppress(OSError, ValueError):
            reply.write(message.encode('utf-8') + b'\n')
            reply.flush()
        busy['count'] -= 1
        busy['last'] = time.monotonic()
        quiet = not busy['count']
    if quiet:
        release_memory_to_os(full_gc=False)


def _guard(busy, parent):
    limit = ORPHAN_SECONDS + _idle_seconds()
    while True:
        time.sleep(GUARD_SECONDS)
        if os.getppid() != parent:
            logger.warning('Flask is gone; the Smart Fade helper process ends itself')
            os._exit(0)
        with busy['lock']:
            if not busy['count'] and time.monotonic() - busy['last'] > limit:
                logger.warning('No transition for %s s; the Smart Fade helper process ends itself', limit)
                os._exit(0)


def serve(source, reply, app):
    busy = {'lock': threading.Lock(), 'count': 0, 'last': time.monotonic()}
    threading.Thread(target=_guard, args=(busy, os.getppid()), name='smart-fade-guard', daemon=True).start()
    for line in source:
        with busy['lock']:
            busy['count'] += 1
            busy['last'] = time.monotonic()
        threading.Thread(target=_answer, args=(app, line, reply, busy), name='smart-fade-transition',
                         daemon=True).start()


def run():
    reply = os.fdopen(os.dup(1), 'wb')
    os.dup2(2, 1)
    _disable_crash_dialog()
    if hasattr(sys.stderr, 'reconfigure'):
        sys.stderr.reconfigure(encoding='utf-8', errors='backslashreplace')
    from app_logging import configure_logging
    from flask_app import app
    from tasks.smart_fade_voice import warmup

    configure_logging()
    warmup()
    serve(sys.stdin.buffer, reply, app)
    sys.stderr.flush()
    os._exit(0)


if __name__ == '__main__':
    run()

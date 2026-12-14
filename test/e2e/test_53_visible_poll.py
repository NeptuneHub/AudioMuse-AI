# AudioMuse-AI - https://github.com/NeptuneHub/AudioMuse-AI
# Copyright (C) 2025 NeptuneHub
# SPDX-License-Identifier: AGPL-3.0-only
#
# This program is free software: you can redistribute it and/or modify it under
# the terms of the GNU Affero General Public License v3.0. See the LICENSE file
# in the project root or <https://www.gnu.org/licenses/agpl-3.0.html>.

"""Exercise the dashboard and task pollers with hung API responses.

Main Features:
* Dashboard timeouts show a retry notice and preserve the last loaded data.
* Cancel refreshes replace pending polls and respect tab visibility.
"""

from datetime import datetime, timedelta, timezone

import pytest
from playwright.sync_api import expect

pytestmark = [pytest.mark.e2e, pytest.mark.browser]

SUMMARY = '/api/dashboard/summary'
ACTIVE = '/api/active_tasks'
CANCEL = '/api/cancel/poll-test'
TIMEOUT_MESSAGE = 'Refresh timed out. Retrying…'


@pytest.fixture
def polling_page(page, page_base_url):
    start = datetime(2026, 1, 1, tzinfo=timezone.utc)
    page.clock.install(time=start)
    page.clock.pause_at(start + timedelta(seconds=1))
    page.add_init_script("""(() => {
        const fetch = window.fetch.bind(window);
        const requests = [];
        let hidden = false;
        Object.defineProperty(document, 'hidden', { get: () => hidden });
        window.pollTest = {
            states: path => requests.filter(request => request.path === path).map(request => request.state),
            respond(path, payload) {
                const request = requests.find(request => request.path === path && request.state === 'pending');
                if (!request) throw new Error('No pending request for ' + path);
                request.state = 'responded';
                request.resolve(Response.json(payload));
            },
            setHidden(value) {
                hidden = value;
                document.dispatchEvent(new Event('visibilitychange'));
            },
        };
        window.fetch = (input, options) => {
            const path = new URL(input, location.href).pathname;
            if (!['/api/dashboard/summary', '/api/active_tasks', '/api/cancel/poll-test',
                  '/api/status/poll-test', '/api/last_task'].includes(path)) {
                return fetch(input, options);
            }
            return new Promise((resolve, reject) => {
                const request = {path, resolve, state: 'pending'};
                requests.push(request);
                options?.signal?.addEventListener('abort', () => {
                    if (request.state !== 'pending') return;
                    request.state = 'aborted';
                    reject(new DOMException('Aborted', 'AbortError'));
                }, {once: true});
            });
        };
    })()""")
    return page, page_base_url


def _states(page, path):
    return page.evaluate('path => pollTest.states(path)', path)


def _respond(page, path, payload):
    page.evaluate('([path, payload]) => pollTest.respond(path, payload)', [path, payload])


def _summary(songs, timestamp):
    return {'content': {'total_songs': songs}, 'stats_updated_at': timestamp, 'generated_at': timestamp,
            'workers': [], 'queue_backlog': [], 'recent_tasks': [], 'cron': []}


@pytest.mark.parametrize('has_snapshot', [False, True])
def test_dashboard_timeout_reports_retry_and_recovers(polling_page, has_snapshot):
    page, base = polling_page
    page.goto(base + '/')
    status = page.locator('#dashboard-refresh-status')
    caption = page.locator('#keynumbers-updated')
    counts = page.locator('#key-numbers')
    assert _states(page, SUMMARY) == ['pending']

    if has_snapshot:
        _respond(page, SUMMARY, _summary(42, 'first snapshot'))
        expect(counts).to_contain_text('42')
        page.clock.run_for(30000)
    else:
        page.evaluate('pollTest.setHidden(true)')
        page.clock.run_for(150000)
        expect(caption).to_have_text('Loading…')
        expect(status).to_be_empty()
        assert _states(page, SUMMARY) == ['aborted']
        page.evaluate('pollTest.setHidden(false)')

    page.clock.run_for(150000)
    expect(status).to_have_role('status')
    expect(status).to_have_text(TIMEOUT_MESSAGE)
    assert _states(page, SUMMARY) == ['responded' if has_snapshot else 'aborted', 'aborted', 'pending']
    if has_snapshot:
        expect(counts).to_contain_text('42')
        expect(caption).to_contain_text('first snapshot')
    else:
        expect(caption).to_be_empty()
        expect(page.locator('#workers-updated')).to_have_text(TIMEOUT_MESSAGE)

    _respond(page, SUMMARY, _summary(43, 'new snapshot'))
    expect(counts).to_contain_text('43')
    expect(caption).to_contain_text('new snapshot')
    expect(status).to_be_empty()


@pytest.mark.parametrize('hide_before_cancel_response', [False, True])
def test_cancel_status_refresh_respects_tab_visibility(polling_page, hide_before_cancel_response):
    page, base = polling_page
    page.goto(base + '/analysis')
    page.wait_for_function("pollTest.states('/api/active_tasks').includes('pending')")
    _respond(page, ACTIVE, {'task_id': 'poll-test', 'state': 'PROGRESS'})
    expect(page.locator('#status-task-id')).to_have_text('poll-test')
    page.clock.run_for(3000)
    assert _states(page, ACTIVE) == ['responded', 'pending']

    page.locator('#cancel-task-btn').click(force=True)
    if hide_before_cancel_response:
        page.evaluate('pollTest.setHidden(true)')
    _respond(page, CANCEL, {'message': 'Cancellation requested'})
    expect(page.locator('#custom-message-box')).to_contain_text('Cancellation requested')

    if hide_before_cancel_response:
        assert _states(page, ACTIVE) == ['responded', 'aborted']
    else:
        assert _states(page, ACTIVE) == ['responded', 'aborted', 'pending']
        page.evaluate('pollTest.setHidden(true)')
        assert _states(page, ACTIVE) == ['responded', 'aborted', 'aborted']
    hidden_states = _states(page, ACTIVE)
    page.clock.run_for(15000)
    assert _states(page, ACTIVE) == hidden_states

    page.evaluate('pollTest.setHidden(false)')
    assert _states(page, ACTIVE) == [*hidden_states, 'pending']
    _respond(page, ACTIVE, {})
    page.wait_for_function("pollTest.states('/api/status/poll-test').includes('pending')")
    _respond(page, '/api/status/poll-test', {'task_id': 'poll-test', 'state': 'REVOKED'})
    expect(page.locator('#status-status')).to_have_text('REVOKED')

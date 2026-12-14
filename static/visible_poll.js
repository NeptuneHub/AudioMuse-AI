/* AudioMuse-AI - https://github.com/NeptuneHub/AudioMuse-AI
 * Copyright (C) 2025 NeptuneHub
 * SPDX-License-Identifier: AGPL-3.0-only
 *
 * This program is free software: you can redistribute it and/or modify it under
 * the terms of the GNU Affero General Public License v3.0. See the LICENSE file
 * in the project root or <https://github.com/NeptuneHub/AudioMuse-AI/blob/main/LICENSE>
 *
 * Polls only while the tab is visible, so a page left open in the background
 * stops querying the server (and its database) until it is looked at again.
 *
 * Used by the dashboard (30 s) and the task page (3 s) in place of a bare
 * setInterval, as `poll(resumed, signal)`. Returning to the tab polls at once
 * and passes resumed = true (also on the first poll), so a page can catch up on
 * what happened while it was hidden. Exactly one request is live at a time:
 * hiding the tab, returning to it, or a request hanging past five intervals (at
 * least 15 s) aborts the older poll through its AbortSignal before a new one
 * starts, so a stale answer can never render over a newer one.
 */
window.AudioMusePollWhenVisible = function (poll, intervalMs) {
    const staleAfterMs = Math.max(intervalMs * 5, 15000);
    let timer;
    let current = null;
    let resumePending = true;

    function abortCurrent() {
        if (current) {
            current.controller.abort();
            current = null;
        }
    }

    async function run() {
        if (document.hidden) return;
        if (current && Date.now() - current.startedAt < staleAfterMs) return;
        abortCurrent();
        const mine = { controller: new AbortController(), startedAt: Date.now() };
        current = mine;
        const resumed = resumePending;
        resumePending = false;
        try {
            await poll(resumed, mine.controller.signal);
        } catch (error) {
            if (!mine.controller.signal.aborted) console.error('Poll failed', error);
        } finally {
            if (current === mine) current = null;
        }
    }

    function updateVisibility() {
        clearInterval(timer);
        abortCurrent();
        if (document.hidden) return;
        resumePending = true;
        void run();
        timer = setInterval(run, intervalMs);
    }

    document.addEventListener('visibilitychange', updateVisibility);
    updateVisibility();
};

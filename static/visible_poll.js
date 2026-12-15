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
 * and passes resumed = true (also on the first poll). The returned function
 * refreshes immediately while visible, aborting any pending poll first.
 * Hiding the tab aborts the pending poll. A poll that takes five intervals
 * (at least 15 s) calls onTimeout, if provided, before retrying.
 */
window.AudioMusePollWhenVisible = function (poll, intervalMs, onTimeout) {
    const staleAfterMs = Math.max(intervalMs * 5, 15000);
    let timer;
    let current = null;
    let resumePending = true;

    function abortCurrent() {
        if (current) {
            const { controller, timeout } = current;
            current = null;
            clearTimeout(timeout);
            controller.abort();
        }
    }

    async function run() {
        if (document.hidden || current) return;
        const controller = new AbortController();
        const timeout = setTimeout(() => {
            abortCurrent();
            if (document.hidden) return;
            onTimeout?.();
            void run();
        }, staleAfterMs);
        const mine = { controller, timeout };
        current = mine;
        const resumed = resumePending;
        resumePending = false;
        try {
            await poll(resumed, mine.controller.signal);
        } catch (error) {
            if (!mine.controller.signal.aborted) console.error('Poll failed', error);
        } finally {
            if (current === mine) {
                clearTimeout(mine.timeout);
                current = null;
            }
        }
    }

    function refreshNow() {
        if (document.hidden) return;
        abortCurrent();
        void run();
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
    return refreshNow;
};

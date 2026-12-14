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
 * setInterval. Returning to the tab polls at once, so the page is never stale
 * when seen, and at most one request is in flight: a tick that lands while the
 * previous one is still running is skipped instead of piling up.
 */
window.AudioMusePollWhenVisible = function (poll, intervalMs) {
    let timer;
    let inFlight = false;
    let refreshOnFinish = false;

    async function run() {
        if (document.hidden || inFlight) return;
        inFlight = true;
        try {
            await poll();
        } finally {
            inFlight = false;
            if (refreshOnFinish) {
                refreshOnFinish = false;
                void run();
            }
        }
    }

    function updateVisibility() {
        clearInterval(timer);
        refreshOnFinish = false;
        if (document.hidden) return;
        if (inFlight) refreshOnFinish = true;
        else void run();
        timer = setInterval(run, intervalMs);
    }

    document.addEventListener('visibilitychange', updateVisibility);
    updateVisibility();
};

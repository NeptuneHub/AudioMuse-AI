(function () {
    const nameInput = document.getElementById('additional-user-name');
    const passInput = document.getElementById('additional-user-password');
    const passConfirmInput = document.getElementById('additional-user-password-confirm');
    const currentInput = document.getElementById('additional-user-current-password');
    const roleInput = document.getElementById('additional-user-role');
    const addBtn = document.getElementById('additional-user-add');
    const addToggleBtn = document.getElementById('add-user-toggle');
    const addCancelBtn = document.getElementById('add-user-cancel');
    const addPanel = document.getElementById('add-user-panel');
    const feedback = document.getElementById('additional-user-feedback');
    const pageFeedback = document.getElementById('users-page-feedback');
    const tbody = document.getElementById('additional-users-tbody');
    const table = document.getElementById('additional-users-table');
    if (!tbody || !table) return;

    const currentUser = table.dataset.currentUser || '';
    const isAdmin = (table.dataset.isAdmin || 'false') === 'true';
    const isSso = (table.dataset.isSso || 'false') === 'true';

    const pwPanel = document.getElementById('change-password-panel');
    const pwTarget = document.getElementById('change-password-target');
    const pwNew = document.getElementById('change-password-new');
    const pwConfirm = document.getElementById('change-password-confirm');
    const pwCurrent = document.getElementById('change-password-current');
    const pwCurrentLabel = document.getElementById('change-password-current-label');
    const pwConfirmHint = document.getElementById('change-password-confirm-hint');
    const pwSave = document.getElementById('change-password-save');
    const pwCancel = document.getElementById('change-password-cancel');
    const pwFeedback = document.getElementById('change-password-feedback');
    let pwTargetId = null;
    let pwTargetName = '';

    const delPanel = document.getElementById('delete-user-panel');
    const delTarget = document.getElementById('delete-user-target');
    const delCurrent = document.getElementById('delete-user-current');
    const delConfirmBtn = document.getElementById('delete-user-confirm');
    const delCancelBtn = document.getElementById('delete-user-cancel');
    const delFeedback = document.getElementById('delete-user-feedback');
    let delTargetId = null;
    let delTargetName = '';

    const disablePanel = document.getElementById('disable-user-panel');
    const disableTitle = document.getElementById('disable-user-title');
    const disableTarget = document.getElementById('disable-user-target');
    const disableMessage = document.getElementById('disable-user-message');
    const disableConfirmBtn = document.getElementById('disable-user-confirm');
    const disableCancelBtn = document.getElementById('disable-user-cancel');
    const disableFeedback = document.getElementById('disable-user-feedback');
    let disableTargetId = null;
    let disableTargetName = '';
    let disableTargetValue = false;

    function feedbackRenderer(el) {
        return function (msg, kind) {
            if (!el) return;
            el.textContent = msg || '';
            el.className = 'inline-feedback';
            if (kind) el.classList.add('status-' + kind);
            el.style.display = msg ? '' : 'none';
        };
    }

    const showFeedback = feedbackRenderer(feedback);
    const showPageFeedback = feedbackRenderer(pageFeedback);
    const showPwFeedback = feedbackRenderer(pwFeedback);
    const showDelFeedback = feedbackRenderer(delFeedback);
    const showDisableFeedback = feedbackRenderer(disableFeedback);

    function formatDate(iso) {
        return iso ? iso.replace('T', ' ').substring(0, 19) : '';
    }

    function roleLabel(role) {
        return role === 'admin' ? 'admin' : 'user';
    }

    function openPasswordPanel(id, username) {
        closeAddPanel();
        closeDeletePanel();
        closeDisablePanel();
        pwTargetId = id;
        pwTargetName = username;
        if (pwTarget) pwTarget.textContent = 'Target user: ' + username;
        const isSelf = currentUser && username === currentUser;
        if (isSelf) {
            if (pwConfirmHint) pwConfirmHint.textContent = 'Confirm this change with your current password.';
            if (pwCurrentLabel) pwCurrentLabel.textContent = 'Current password';
            if (pwCurrent) pwCurrent.placeholder = 'your current password';
        } else {
            if (pwConfirmHint) pwConfirmHint.textContent = 'You are changing the password of "' + username + '". Enter your admin password to confirm this operation.';
            if (pwCurrentLabel) pwCurrentLabel.textContent = 'Your admin password';
            if (pwCurrent) pwCurrent.placeholder = 'your admin password';
        }
        if (pwNew) pwNew.value = '';
        if (pwConfirm) pwConfirm.value = '';
        if (pwCurrent) pwCurrent.value = '';
        showPwFeedback('', null);
        if (pwPanel) {
            pwPanel.style.display = '';
            pwPanel.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
        }
        if (pwNew) pwNew.focus();
    }

    function closePasswordPanel() {
        pwTargetId = null;
        pwTargetName = '';
        if (pwPanel) pwPanel.style.display = 'none';
        if (pwNew) pwNew.value = '';
        if (pwConfirm) pwConfirm.value = '';
        if (pwCurrent) pwCurrent.value = '';
        showPwFeedback('', null);
    }

    function openDeletePanel(id, username) {
        closeAddPanel();
        closePasswordPanel();
        closeDisablePanel();
        delTargetId = id;
        delTargetName = username;
        if (delTarget) delTarget.textContent = 'Target user: ' + username;
        if (delCurrent) delCurrent.value = '';
        showDelFeedback('', null);
        if (delPanel) {
            delPanel.style.display = '';
            delPanel.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
        }
        if (delCurrent) delCurrent.focus();
    }

    function closeDeletePanel() {
        delTargetId = null;
        delTargetName = '';
        if (delPanel) delPanel.style.display = 'none';
        if (delCurrent) delCurrent.value = '';
        showDelFeedback('', null);
    }

    function openAddPanel() {
        closePasswordPanel();
        closeDeletePanel();
        closeDisablePanel();
        if (nameInput) nameInput.value = '';
        if (passInput) passInput.value = '';
        if (passConfirmInput) passConfirmInput.value = '';
        if (currentInput) currentInput.value = '';
        if (roleInput) roleInput.value = 'user';
        showFeedback('', null);
        if (addPanel) {
            addPanel.style.display = '';
            addPanel.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
        }
        if (nameInput) nameInput.focus();
    }

    function closeAddPanel() {
        if (addPanel) addPanel.style.display = 'none';
        if (nameInput) nameInput.value = '';
        if (passInput) passInput.value = '';
        if (passConfirmInput) passConfirmInput.value = '';
        if (currentInput) currentInput.value = '';
        if (roleInput) roleInput.value = 'user';
        showFeedback('', null);
    }

    function openDisablePanel(id, username, currentlyDisabled) {
        closeAddPanel();
        closePasswordPanel();
        closeDeletePanel();
        disableTargetId = id;
        disableTargetName = username;
        disableTargetValue = !currentlyDisabled;
        const action = disableTargetValue ? 'Disable' : 'Enable';
        if (disableTitle) disableTitle.textContent = action + ' user';
        if (disableTarget) disableTarget.textContent = 'Target user: ' + username;
        if (disableMessage) {
            disableMessage.textContent = disableTargetValue
                ? 'A disabled account cannot sign in, and its active sessions end immediately. The account is kept and can be enabled again.'
                : 'This account will be able to sign in with its password again.';
        }
        if (disableConfirmBtn) {
            disableConfirmBtn.textContent = action + ' user';
            disableConfirmBtn.className = disableTargetValue ? 'btn btn-danger' : 'btn btn-primary';
        }
        showDisableFeedback('', null);
        if (disablePanel) {
            disablePanel.style.display = '';
            disablePanel.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
        }
        if (disableConfirmBtn) disableConfirmBtn.focus();
    }

    function closeDisablePanel() {
        disableTargetId = null;
        disableTargetName = '';
        disableTargetValue = false;
        if (disablePanel) disablePanel.style.display = 'none';
        showDisableFeedback('', null);
    }

    function renderUsers(users) {
        tbody.innerHTML = '';
        if (!users || users.length === 0) {
            const tr = document.createElement('tr');
            const td = document.createElement('td');
            td.colSpan = 4;
            td.style.padding = '0.75rem';
            td.style.opacity = '0.7';
            td.textContent = 'No users to display.';
            tr.appendChild(td);
            tbody.appendChild(tr);
            return;
        }
        users.forEach(function (u) {
            const tr = document.createElement('tr');
            const tdName = document.createElement('td');
            tdName.className = 'users-cell-name';
            tdName.setAttribute('data-label', 'Username');
            tdName.style.padding = '0.5rem';
            tdName.textContent = u.username;
            const tdRole = document.createElement('td');
            tdRole.className = 'users-cell-role';
            tdRole.setAttribute('data-label', 'Role');
            tdRole.style.padding = '0.5rem';
            tdRole.textContent = u.sso
                ? roleLabel(u.role) + ' (SSO)'
                : roleLabel(u.role) + (u.disabled ? ' (disabled)' : '');
            const tdCreated = document.createElement('td');
            tdCreated.className = 'users-cell-created';
            tdCreated.setAttribute('data-label', 'Created');
            tdCreated.style.padding = '0.5rem';
            tdCreated.textContent = formatDate(u.created_at);
            const tdAct = document.createElement('td');
            tdAct.className = 'users-cell-actions';
            tdAct.setAttribute('data-label', 'Actions');
            tdAct.style.padding = '0.5rem';
            tdAct.style.textAlign = 'right';

            const isSelf = currentUser && u.username === currentUser;

            if ((isAdmin || isSelf) && !u.sso && !isSso) {
                const pw = document.createElement('button');
                pw.type = 'button';
                pw.className = 'btn btn-primary';
                pw.textContent = 'Change password';
                pw.style.marginRight = '0.5rem';
                pw.addEventListener('click', function () { openPasswordPanel(u.id, u.username); });
                tdAct.appendChild(pw);
            }

            if (isAdmin && !u.sso && !isSelf) {
                const toggle = document.createElement('button');
                toggle.type = 'button';
                toggle.className = u.disabled ? 'btn btn-primary' : 'btn btn-danger';
                toggle.textContent = u.disabled ? 'Enable' : 'Disable';
                toggle.style.marginRight = '0.5rem';
                toggle.addEventListener('click', function () {
                    openDisablePanel(u.id, u.username, u.disabled);
                });
                tdAct.appendChild(toggle);
            }

            if (isAdmin && !isSso) {
                if (isSelf) {
                    const span = document.createElement('span');
                    span.style.opacity = '0.7';
                    span.textContent = '(current user)';
                    tdAct.appendChild(span);
                } else {
                    const del = document.createElement('button');
                    del.type = 'button';
                    del.className = 'btn btn-danger';
                    del.textContent = 'Delete';
                    del.addEventListener('click', function () { openDeletePanel(u.id, u.username); });
                    tdAct.appendChild(del);
                }
            } else if (isSelf) {
                const span = document.createElement('span');
                span.style.opacity = '0.7';
                span.textContent = '(current user)';
                tdAct.appendChild(span);
            }

            tr.appendChild(tdName);
            tr.appendChild(tdRole);
            tr.appendChild(tdCreated);
            tr.appendChild(tdAct);
            tbody.appendChild(tr);
        });
    }

    function loadUsers() {
        fetch('/api/users', { credentials: 'same-origin' })
            .then(function (r) {
                if (r.ok) return r.json();
                return r.json().catch(function () { return null; }).then(function (data) {
                    throw new Error(apiErrorText(data, 'Failed to load users (' + r.status + ').'));
                });
            })
            .then(function (data) { renderUsers((data && data.users) || []); })
            .catch(function (err) { showPageFeedback(err.message || 'Failed to load users.', 'error'); });
    }

    function setUserDisabled() {
        if (disableTargetId === null || !disableConfirmBtn) return;
        const disabled = disableTargetValue;
        const targetName = disableTargetName;
        disableConfirmBtn.disabled = true;
        showDisableFeedback(disabled ? 'Disabling user...' : 'Enabling user...', 'info');
        fetch('/api/users/' + encodeURIComponent(disableTargetId) + '/disabled', {
            method: 'PUT',
            credentials: 'same-origin',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ disabled: disabled })
        })
            .then(function (r) {
                return r.json().catch(function () { return null; }).then(function (data) { return { ok: r.ok, status: r.status, data: data }; });
            })
            .then(function (res) {
                if (!res.ok) throw new Error(apiErrorText(res.data, 'Failed to update user status (' + res.status + ').'));
                closeDisablePanel();
                showPageFeedback('User "' + targetName + '" ' + (disabled ? 'disabled' : 'enabled') + '.', 'success');
                loadUsers();
            })
            .catch(function (err) {
                showDisableFeedback(err.message || 'Failed to update user status.', 'error');
            })
            .finally(function () { disableConfirmBtn.disabled = false; });
    }

    function addUser() {
        const username = (nameInput.value || '').trim();
        const password = passInput.value || '';
        const passwordConfirm = (passConfirmInput && passConfirmInput.value) || '';
        const currentPw = (currentInput && currentInput.value) || '';
        const role = (roleInput && roleInput.value) || 'user';
        if (!username || !password) {
            showFeedback('Username and password are required.', 'error');
            return;
        }
        if (password !== passwordConfirm) {
            showFeedback('Passwords do not match.', 'error');
            return;
        }
        if (!currentPw) {
            showFeedback('Your admin password is required to confirm.', 'error');
            return;
        }
        addBtn.disabled = true;
        showFeedback('Creating user...', 'info');
        fetch('/api/users', {
            method: 'POST',
            credentials: 'same-origin',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                username: username,
                password: password,
                current_password: currentPw,
                role: role
            })
        })
            .then(function (r) {
                return r.json().catch(function () { return null; }).then(function (data) { return { ok: r.ok, status: r.status, data: data }; });
            })
            .then(function (res) {
                if (!res.ok) throw new Error(apiErrorText(res.data, 'Failed to create user (' + res.status + ').'));
                closeAddPanel();
                showPageFeedback('User "' + username + '" created.', 'success');
                loadUsers();
            })
            .catch(function (err) {
                if (currentInput) currentInput.value = '';
                showFeedback(err.message || 'Failed to create user.', 'error');
            })
            .finally(function () { addBtn.disabled = false; });
    }

    function deleteUser() {
        if (delTargetId === null) return;
        const currentPw = (delCurrent && delCurrent.value) || '';
        if (!currentPw) {
            showDelFeedback('Your admin password is required to confirm.', 'error');
            return;
        }
        delConfirmBtn.disabled = true;
        showDelFeedback('Deleting user...', 'info');
        const targetName = delTargetName;
        fetch('/api/users/' + encodeURIComponent(delTargetId), {
            method: 'DELETE',
            credentials: 'same-origin',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ current_password: currentPw })
        })
            .then(function (r) {
                return r.json().catch(function () { return null; }).then(function (data) { return { ok: r.ok, status: r.status, data: data }; });
            })
            .then(function (res) {
                if (!res.ok) throw new Error(apiErrorText(res.data, 'Failed to delete user (' + res.status + ').'));
                closeDeletePanel();
                showPageFeedback('User "' + targetName + '" deleted.', 'success');
                loadUsers();
            })
            .catch(function (err) {
                if (delCurrent) delCurrent.value = '';
                showDelFeedback(err.message || 'Failed to delete user.', 'error');
            })
            .finally(function () { delConfirmBtn.disabled = false; });
    }

    function savePassword() {
        if (pwTargetId === null) return;
        const newPw = (pwNew && pwNew.value) || '';
        const confirmPw = (pwConfirm && pwConfirm.value) || '';
        const currentPw = (pwCurrent && pwCurrent.value) || '';
        if (!newPw) {
            showPwFeedback('New password cannot be empty.', 'error');
            return;
        }
        if (newPw !== confirmPw) {
            showPwFeedback('Passwords do not match.', 'error');
            return;
        }
        if (!currentPw) {
            showPwFeedback('Your password is required to confirm this change.', 'error');
            return;
        }
        pwSave.disabled = true;
        showPwFeedback('Updating password...', 'info');
        const targetName = pwTargetName;
        fetch('/api/users/' + encodeURIComponent(pwTargetId) + '/password', {
            method: 'PUT',
            credentials: 'same-origin',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ password: newPw, current_password: currentPw })
        })
            .then(function (r) {
                return r.json().catch(function () { return null; }).then(function (data) { return { ok: r.ok, status: r.status, data: data }; });
            })
            .then(function (res) {
                if (!res.ok) throw new Error(apiErrorText(res.data, 'Failed to update password (' + res.status + ').'));
                showPwFeedback('Password for "' + targetName + '" updated.', 'success');
                if (pwNew) pwNew.value = '';
                if (pwConfirm) pwConfirm.value = '';
                if (pwCurrent) pwCurrent.value = '';
                closePasswordPanel();
            })
            .catch(function (err) {
                if (pwCurrent) pwCurrent.value = '';
                showPwFeedback(err.message || 'Failed to update password.', 'error');
            })
            .finally(function () { pwSave.disabled = false; });
    }

    function submitOnEnter(el, action) {
        if (!el) return;
        el.addEventListener('keydown', function (e) {
            if (e.key === 'Enter') {
                e.preventDefault();
                action();
            }
        });
    }

    if (addBtn) addBtn.addEventListener('click', addUser);
    if (addToggleBtn) addToggleBtn.addEventListener('click', openAddPanel);
    if (addCancelBtn) addCancelBtn.addEventListener('click', closeAddPanel);
    if (pwSave) pwSave.addEventListener('click', savePassword);
    if (pwCancel) pwCancel.addEventListener('click', closePasswordPanel);
    if (delConfirmBtn) delConfirmBtn.addEventListener('click', deleteUser);
    if (delCancelBtn) delCancelBtn.addEventListener('click', closeDeletePanel);
    if (disableConfirmBtn) disableConfirmBtn.addEventListener('click', setUserDisabled);
    if (disableCancelBtn) disableCancelBtn.addEventListener('click', closeDisablePanel);
    [nameInput, passInput, passConfirmInput, currentInput].forEach(function (el) {
        submitOnEnter(el, addUser);
    });
    [pwNew, pwConfirm, pwCurrent].forEach(function (el) {
        submitOnEnter(el, savePassword);
    });
    submitOnEnter(delCurrent, deleteUser);
    if (document.readyState === 'loading') {
        document.addEventListener('DOMContentLoaded', loadUsers);
    } else {
        loadUsers();
    }
})();

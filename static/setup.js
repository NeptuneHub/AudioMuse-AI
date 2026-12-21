var serverFields = {
    jellyfin: [
        {name: 'JELLYFIN_URL', label: 'Jellyfin URL', placeholder: 'http://your-jellyfin-server:8096', tooltip: 'Base URL of your Jellyfin server, including http:// or https:// and the port. Must be reachable from the AudioMuse-AI container.'},
        {name: 'JELLYFIN_USER_ID', label: 'Jellyfin user ID', placeholder: 'your-user-id', tooltip: "The Jellyfin user whose library AudioMuse-AI will read. Find the ID in Jellyfin under Dashboard \u2192 Users \u2192 (your user) \u2192 the URL contains userId=..."},
        {name: 'JELLYFIN_TOKEN', label: 'Jellyfin API token', placeholder: 'your-api-token', tooltip: 'API key for that Jellyfin user. Create one in Jellyfin under Dashboard \u2192 API Keys.'}
    ],
    navidrome: [
        {name: 'NAVIDROME_URL', label: 'Navidrome / OpenSubsonic URL', placeholder: 'http://your-navidrome-server:4533', tooltip: 'Base URL of your Navidrome or other OpenSubsonic server, including http:// or https:// and the port.', required: true, authGroup: 'always'},
        {name: 'NAVIDROME_USER', label: 'Username', placeholder: 'your-username', tooltip: 'OpenSubsonic username used with password authentication.', required: true, authGroup: 'password'},
        {name: 'NAVIDROME_PASSWORD', label: 'Password', placeholder: 'your-password', tooltip: 'OpenSubsonic password used with username authentication.', required: true, authGroup: 'password'},
        {name: 'NAVIDROME_API_KEY', label: 'OpenSubsonic API key', placeholder: 'your-api-key', tooltip: 'OpenSubsonic apiKeyAuthentication token. When this mode is selected, username/password are not sent (do not combine with u=).', required: true, authGroup: 'apikey'}
    ],
    lyrion: [
        {name: 'LYRION_URL', label: 'Lyrion URL', placeholder: 'http://your-lyrion-server:9000', tooltip: 'Base URL of your Lyrion (Logitech Media Server) instance, including http:// and the port.'}
    ],
    emby: [
        {name: 'EMBY_URL', label: 'Emby URL', placeholder: 'http://your-emby-server:8096', tooltip: 'Base URL of your Emby server, including http:// or https:// and the port.'},
        {name: 'EMBY_USER_ID', label: 'Emby user ID', placeholder: 'your-user-id', tooltip: 'The Emby user whose library AudioMuse-AI will read. Find the ID in Emby under Dashboard \u2192 Users \u2192 (your user).'},
        {name: 'EMBY_TOKEN', label: 'Emby API token', placeholder: 'your-api-token', tooltip: 'API key for that Emby user. Create one in Emby under Dashboard \u2192 API Keys.'}
    ],
    plex: [
        {name: 'PLEX_URL', label: 'Plex URL', placeholder: 'http://your-plex-server:32400', tooltip: 'Base URL of your Plex Media Server, including http:// or https:// and the port (default 32400). Must be reachable from the AudioMuse-AI container.'},
        {name: 'PLEX_TOKEN', label: 'Plex API token', placeholder: 'your-plex-token', tooltip: 'Your X-Plex-Token for the server. See https://support.plex.tv/articles/204059436-finding-an-authentication-token-x-plex-token/ to find it.'}
    ]
};

var testFeedback = document.getElementById('test-feedback');
var saveFeedback = document.getElementById('save-feedback');
var saveButton = document.getElementById('save-button');
var serverConfigFields = document.getElementById('server-config-fields');
var advancedFields = document.getElementById('advanced-fields');
var authCredentials = document.getElementById('auth-credentials');
var authAdminExists = document.getElementById('auth-admin-exists');
var apiTokenRow = document.getElementById('api-token-row');
var authCredentialInputs = [
    document.getElementById('AUDIOMUSE_USER'),
    document.getElementById('AUDIOMUSE_PASSWORD'),
    document.getElementById('AUDIOMUSE_PASSWORD_CONFIRM'),
    document.getElementById('JWT_SECRET')
];
var setupForm = document.getElementById('setup-form');
var musicLibrariesSection = document.getElementById('music-libraries-section');
var musicLibrariesList = document.getElementById('music-libraries-list');
var musicLibrariesHint = document.getElementById('music-libraries-hint');
var serverValues = {};
var serverSecretHasValue = {};
var originalValues = {};
var currentSelectedLibraries = [];  // comma-split MUSIC_LIBRARIES from /api/setup
var currentLibraryCheckboxes = [];  // array of HTMLInputElement (checkbox) rendered in the section
var currentNoRestrictionCheckbox = null;  // pseudo-entry: when checked, MUSIC_LIBRARIES = '' (scan all, auto-grow)
// Set from GET /api/setup: when true, an admin already exists in
// audiomuse_users and the setup wizard must not allow editing admin
// credentials here. User management happens in /users instead.
var hasAdminUser = false;
var OIDC_INPUT_IDS = [
    'OIDC_ISSUER_URL', 'OIDC_CLIENT_ID', 'OIDC_CLIENT_SECRET', 'OIDC_SCOPES',
    'OIDC_USERNAME_CLAIM', 'OIDC_GROUPS_CLAIM', 'OIDC_USER_GROUP', 'OIDC_ADMIN_GROUP', 'OIDC_BUTTON_LABEL',
    'OIDC_REDIRECT_URI', 'OIDC_CA_CERT', 'OIDC_VERIFY_TLS'
];
var OIDC_REQUIRED_IDS = new Set(['OIDC_ISSUER_URL', 'OIDC_CLIENT_ID', 'OIDC_USER_GROUP', 'OIDC_ADMIN_GROUP']);
var oidcAutoCallbackUrl = '';
var oidcAutoLogoutUrl = '';
var oidcTestRevision = 0;

function fillSecretOrValue(input, name, basicData, secretHasValue) {
    if (!input) {
        return;
    }
    if (secretHasValue[name]) {
        input.value = '********';
    } else {
        input.value = basicData[name] || '';
    }
    input.dataset.originalValue = input.value;
}

function updateOidcCallbackDisplay() {
    var out = document.getElementById('oidc-callback-url');
    var override = document.getElementById('OIDC_REDIRECT_URI');
    if (!out) {
        return;
    }
    var typed = override ? override.value.trim() : '';
    out.value = typed || oidcAutoCallbackUrl;
    document.getElementById('oidc-copy-feedback').textContent = 'Use this exact URL when creating the application at your provider.';
    var logoutUrl = oidcAutoLogoutUrl;
    try {
        var parsed = new URL(out.value);
        var callbackPath = '/auth/oidc/callback';
        if (parsed.pathname.endsWith(callbackPath)) {
            parsed.pathname = parsed.pathname.slice(0, -callbackPath.length) + '/auth/oidc/backchannel-logout';
            parsed.search = '';
            parsed.hash = '';
            logoutUrl = parsed.href;
        }
    } catch (err) { /* The issuer/save validation will show invalid URL errors. */ }
    document.getElementById('oidc-logout-url').value = logoutUrl;
    document.getElementById('oidc-logout-copy-feedback').textContent = 'Register this URL for provider-initiated session revocation.';
}

async function copyOidcUrl(inputId, feedbackId, label) {
    var input = document.getElementById(inputId);
    var feedback = document.getElementById(feedbackId);
    try {
        if (navigator.clipboard && window.isSecureContext) {
            await navigator.clipboard.writeText(input.value);
        } else {
            input.select();
            if (!document.execCommand('copy')) { // NOSONAR(S1874) - fallback for plain HTTP/IP hosts where the Clipboard API is unavailable
                throw new Error('Clipboard unavailable');
            }
        }
        feedback.textContent = label + ' copied.';
    } catch {
        input.focus();
        input.select();
        feedback.textContent = label + ' selected. Copy it using your browser or keyboard.';
    }
}

function updateOidcVisibility(authEnabled) {
    var section = document.getElementById('oidc-section');
    var details = document.getElementById('oidc-details');
    var enabledSelect = document.getElementById('OIDC_ENABLED');
    if (!section || !details || !enabledSelect) {
        return;
    }
    section.style.display = authEnabled ? 'block' : 'none';
    enabledSelect.disabled = !authEnabled;
    var oidcOn = authEnabled && enabledSelect.value === 'true';
    details.style.display = oidcOn ? 'block' : 'none';
    var disableNotice = document.getElementById('oidc-disable-notice');
    if (disableNotice) {
        disableNotice.hidden = !authEnabled || enabledSelect.value !== 'false' || enabledSelect.dataset.originalValue !== 'true';
    }
    OIDC_INPUT_IDS.forEach(function(id) {
        var input = document.getElementById(id);
        if (input) {
            input.disabled = !oidcOn;
            input.required = oidcOn && OIDC_REQUIRED_IDS.has(id);
        }
    });
    var testButton = document.getElementById('oidc-test-button');
    if (testButton) {
        testButton.disabled = !oidcOn;
    }
}

function testOidcProvider() {
    var button = document.getElementById('oidc-test-button');
    var feedback = document.getElementById('oidc-test-feedback');
    var issuerInput = document.getElementById('OIDC_ISSUER_URL');
    var issuer = issuerInput ? issuerInput.value.trim() : '';
    var certificateInput = document.getElementById('OIDC_CA_CERT');
    var verifySelect = document.getElementById('OIDC_VERIFY_TLS');
    var revision = ++oidcTestRevision;
    button.disabled = true;
    feedback.className = 'status-pending inline-feedback';
    feedback.style.display = 'block';
    feedback.textContent = 'Checking provider discovery...';
    fetch('/api/setup/oidc/test', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ config: {
            OIDC_ISSUER_URL: issuer,
            OIDC_CA_CERT: certificateInput ? certificateInput.value : '',
            OIDC_VERIFY_TLS: verifySelect ? verifySelect.value : 'true'
        } })
    }).then(function(resp) {
        return resp.json().catch(function() { return {}; }).then(function(data) {
            if (!resp.ok) {
                throw new Error(apiErrorText(data, 'Unable to test the provider (HTTP ' + resp.status + ').'));
            }
            return data;
        });
    }).then(function(data) {
        if (revision !== oidcTestRevision) { return; }
        issuerInput.value = data.issuer;
        feedback.className = 'status-success inline-feedback';
        feedback.textContent = 'Provider found: ' + data.issuer + '. Save and try an SSO login to verify the client credentials and permissions.';
    }).catch(function(err) {
        if (revision !== oidcTestRevision) { return; }
        feedback.className = 'status-failure inline-feedback';
        feedback.textContent = 'Provider test failed: ' + err.message;
    }).finally(function() {
        if (revision === oidcTestRevision) {
            button.disabled = document.getElementById('AUTH_ENABLED').value !== 'true' || document.getElementById('OIDC_ENABLED').value !== 'true';
        }
    });
}

function invalidateOidcTest() {
    oidcTestRevision++;
    document.getElementById('oidc-test-feedback').style.display = 'none';
    updateOidcVisibility(document.getElementById('AUTH_ENABLED').value === 'true');
}

function updateAuthVisibility() {
    var authEnabled = document.getElementById('AUTH_ENABLED').value === 'true';
    var showAdminCreds = authEnabled && !hasAdminUser;
    authCredentials.style.display = authEnabled ? 'grid' : 'none';
    if (authAdminExists) {
        authAdminExists.style.display = (authEnabled && hasAdminUser) ? 'block' : 'none';
    }
    // Hide the three admin-credential wrappers when an admin already exists.
    var adminWrappers = document.querySelectorAll('.auth-admin-credential');
    for (var i = 0; i < adminWrappers.length; i++) {
        adminWrappers[i].style.display = showAdminCreds ? '' : 'none';
    }
    apiTokenRow.style.display = authEnabled ? 'block' : 'none';
    authCredentialInputs.forEach(function(input) {
        if (!input) {
            return;
        }
        // JWT_SECRET stays editable whenever auth is enabled, regardless of
        // whether an admin already exists.
        var isAdminCred = input.id !== 'JWT_SECRET';
        var enabledForInput = isAdminCred ? showAdminCreds : authEnabled;
        input.disabled = !enabledForInput;
        var label = document.querySelector('label[for="' + input.id + '"]');
        if (isAdminCred) {
            input.required = enabledForInput;
            if (label) {
                if (enabledForInput) {
                    label.classList.add('required-label');
                } else {
                    label.classList.remove('required-label');
                }
            }
        }
    });
    var apiTokenInput = document.getElementById('API_TOKEN');
    if (apiTokenInput) {
        apiTokenInput.disabled = !authEnabled;
        apiTokenInput.required = false;
        var label = document.querySelector('label[for="API_TOKEN"]');
        if (label) {
            // Update only the leading text node so the info-tooltip element is preserved.
            var newText = authEnabled ? 'API token (optional) ' : 'API token ';
            if (label.firstChild && label.firstChild.nodeType === Node.TEXT_NODE) {
                label.firstChild.nodeValue = newText;
            } else {
                label.insertBefore(document.createTextNode(newText), label.firstChild);
            }
        }
    }
    updateOidcVisibility(authEnabled);
}

function createInputField(field, value) {
    var row = document.createElement('div');
    row.className = 'field-row';
    var label = document.createElement('label');
    label.setAttribute('for', field.name);
    if (field.tooltip) {
        label.classList.add('label-with-tooltip');
        label.appendChild(document.createTextNode(field.label));
        var tt = document.createElement('span');
        tt.className = 'info-tooltip';
        tt.setAttribute('tabindex', '0');
        var icon = document.createElement('span');
        icon.className = 'info-icon';
        var text = document.createElement('span');
        text.className = 'tooltip-text';
        text.textContent = field.tooltip;
        tt.appendChild(icon);
        tt.appendChild(text);
        label.appendChild(document.createTextNode(' '));
        label.appendChild(tt);
    } else {
        label.textContent = field.label;
    }
    var input;
    var selectOptions = null;
    if (Array.isArray(field.options) && field.options.length > 0) {
        selectOptions = field.options.map(function(opt) { return String(opt); });
    } else if (field.type === 'boolean' && !field.secret) {
        selectOptions = ['true', 'false'];
    }
    if (selectOptions) {
        input = document.createElement('select');
    } else if (field.type === 'textarea') {
        input = document.createElement('textarea');
    } else {
        input = document.createElement('input');
    }
    input.id = field.name;
    input.name = field.name;
    if (field.required) {
        input.required = true;
    }
    if (selectOptions) {
        // For booleans, normalize the incoming value (which may be 'True',
        // 'False', '1', '0', etc. from the API) to canonical 'true'/'false'.
        // For enums, do a case-insensitive match against the canonical
        // options so legacy stale-cased entries (e.g. 'DBSCAN') still display
        // selected - saving will persist the canonical casing.
        var normalized = '';
        if (value !== undefined && value !== null && String(value) !== '') {
            var raw = String(value).trim();
            if (field.type === 'boolean') {
                normalized = normalizeFlagValue(raw, '');
            } else {
                for (var oi = 0; oi < selectOptions.length; oi++) {
                    if (selectOptions[oi].toLowerCase() === raw.toLowerCase()) {
                        normalized = selectOptions[oi];
                        break;
                    }
                }
            }
        }
        // Fall back to the python-side default if the stored value didn't
        // match anything. field.placeholder was loaded from `field.default`
        // by renderAdvancedFields, so it's the canonical default for enums.
        if (!normalized && field.placeholder) {
            for (var pi = 0; pi < selectOptions.length; pi++) {
                if (selectOptions[pi].toLowerCase() === String(field.placeholder).toLowerCase()) {
                    normalized = selectOptions[pi];
                    break;
                }
            }
        }
        // Last-resort fallback so the <select> never reflects 'no choice'
        // (which would silently submit the first option anyway).
        if (!normalized) {
            normalized = selectOptions[0];
        }
        selectOptions.forEach(function(opt) {
            var optEl = document.createElement('option');
            optEl.value = opt;
            optEl.textContent = opt;
            if (opt === normalized) {
                optEl.selected = true;
            }
            input.appendChild(optEl);
        });
        input.value = normalized;
        var original = field.originalValue !== undefined ? field.originalValue : normalized;
        input.dataset.originalValue = field.type === 'boolean' ? normalizeFlagValue(original, original) : original;
    } else {
        if (field.inputType) {
            input.type = field.inputType;
        } else {
            input.type = 'text';
        }
        if (field.placeholder) {
            input.placeholder = field.placeholder;
        }
        var hasSecretValue = false;
        if (field.secret) {
            if (field.has_value) {
                hasSecretValue = true;
            }
        }
        if (field.secret) {
            if (field.name === 'AUDIOMUSE_PASSWORD') {
                input.value = '';
                input.dataset.originalValue = field.originalValue !== undefined ? field.originalValue : '';
            } else if (hasSecretValue) {
                input.value = '********';
                input.dataset.originalValue = field.originalValue !== undefined ? field.originalValue : '********';
            } else {
                if (value) {
                    input.value = value;
                } else {
                    input.value = '';
                }
                input.dataset.originalValue = field.originalValue !== undefined ? field.originalValue : input.value;
            }
        } else {
            if (value) {
                input.value = value;
            } else {
                input.value = '';
            }
            input.dataset.originalValue = field.originalValue !== undefined ? field.originalValue : input.value;
        }
        if (field.type === 'boolean') {
            input.type = 'text';
            input.placeholder = 'true or false';
        }
        if (field.secret) {
            input.type = 'password';
            // Stop the browser password manager from autofilling a saved
            // credential over the masked '********' placeholder; that wrong
            // value would then be submitted and overwrite the stored secret.
            input.setAttribute('autocomplete', 'new-password');
        } else {
            input.setAttribute('autocomplete', 'off');
        }
    }
    if (field.required) {
        label.classList.add('required-label');
    }
    row.appendChild(label);
    row.appendChild(input);
    if (field.description) {
        var hint = document.createElement('small');
        hint.textContent = field.description;
        row.appendChild(hint);
    }
    return row;
}

function detectNavidromeAuthMode(values, hasValueMap) {
    values = values || {};
    hasValueMap = hasValueMap || {};
    var keyValue = values.NAVIDROME_API_KEY || '';
    if (hasValueMap.NAVIDROME_API_KEY || (keyValue && keyValue !== '********')) {
        return 'apikey';
    }
    return 'password';
}

function getNavidromeAuthMode() {
    var selected = document.querySelector('input[name="navidrome_auth_mode"]:checked');
    return selected ? selected.value : 'password';
}

function applyNavidromeAuthMode() {
    var mode = getNavidromeAuthMode();
    var rows = serverConfigFields.querySelectorAll('[data-auth-group]');
    for (var row of rows) {
        var group = row.dataset.authGroup;
        var active = (group === 'always') || (group === mode);
        row.style.display = active ? '' : 'none';
        var input = row.querySelector('input, textarea, select');
        if (!input) {
            continue;
        }
        input.disabled = !active;
        input.required = active && (group === 'always' || group === mode);
        if (active && !input.value && input.dataset.originalValue) {
            input.value = input.dataset.originalValue;
        }
    }
    updateTestButtonState();
}

function renderNavidromeAuthModeSelector(initialMode) {
    var row = document.createElement('div');
    row.className = 'field-row';
    row.id = 'navidrome-auth-mode-row';
    var label = document.createElement('label');
    label.textContent = 'Authentication method';
    label.classList.add('required-label');
    row.appendChild(label);

    function addOption(value, text) {
        var optLabel = document.createElement('label');
        optLabel.style.display = 'flex';
        optLabel.style.alignItems = 'center';
        optLabel.style.gap = '0.5rem';
        optLabel.style.fontWeight = '500';
        optLabel.style.marginBottom = '0.35rem';
        var input = document.createElement('input');
        input.type = 'radio';
        input.style.width = 'auto';
        input.style.flex = '0 0 auto';
        input.style.margin = '0';
        input.name = 'navidrome_auth_mode';
        input.value = value;
        input.checked = (initialMode === value);
        input.addEventListener('change', applyNavidromeAuthMode);
        optLabel.appendChild(input);
        optLabel.appendChild(document.createTextNode(text));
        row.appendChild(optLabel);
    }

    addOption('password', 'Username + password (classic OpenSubsonic / Navidrome)');
    addOption('apikey', 'OpenSubsonic API key (apiKeyAuthentication)');
    var hint = document.createElement('small');
    hint.textContent = 'Choose one method. API key mode sends apiKey= and does not send u=/p=.';
    row.appendChild(hint);
    return row;
}

function renderServerFields(serverType, values, hasValueMap) {
    hasValueMap = hasValueMap || {};
    serverConfigFields.innerHTML = '';
    if (!serverFields[serverType]) {
        updateTestButtonState();
        return;
    }
    var fields = serverFields[serverType];
    var authMode = (serverType === 'navidrome')
        ? detectNavidromeAuthMode(values, hasValueMap)
        : null;
    var authModeRowInserted = false;
    fields.forEach(function(field) {
        var value = '';
        if (values[field.name]) {
            value = values[field.name];
        }
        var secret = false;
        var secretKeys = ['NAVIDROME_PASSWORD', 'NAVIDROME_API_KEY', 'AUDIOMUSE_PASSWORD', 'API_TOKEN', 'JELLYFIN_TOKEN', 'EMBY_TOKEN', 'PLEX_TOKEN'];
        for (var i = 0; i < secretKeys.length; i++) {
            if (secretKeys[i] === field.name) {
                secret = true;
                break;
            }
        }
        if (field.name.indexOf('_API_KEY') !== -1) {
            secret = true;
        }
        var hasValue = false;
        if (hasValueMap) {
            if (hasValueMap[field.name]) {
                hasValue = true;
            }
        }
        if (serverType === 'navidrome' && field.authGroup === 'password' && !authModeRowInserted) {
            serverConfigFields.appendChild(renderNavidromeAuthModeSelector(authMode));
            authModeRowInserted = true;
        }
        var fieldCopy = {
            name: field.name,
            label: field.label,
            placeholder: field.placeholder,
            required: field.required !== false,
            secret: secret,
            has_value: hasValue,
            tooltip: field.tooltip,
            originalValue: originalValues[field.name] !== undefined ? originalValues[field.name] : value
        };
        var row = createInputField(fieldCopy, value);
        if (field.authGroup) {
            row.dataset.authGroup = field.authGroup;
        }
        serverConfigFields.appendChild(row);
    });
    if (serverType === 'navidrome') {
        applyNavidromeAuthMode();
    }
    maybeRenderPlexPin(serverType);
    updateTestButtonState();
}

function maybeRenderPlexPin(serverType) {
    if (window.PlexLink) {
        window.PlexLink.stop();
    }
    if (serverType !== 'plex' || !window.PlexLink) {
        return;
    }
    if (!document.getElementById('PLEX_TOKEN')) {
        return;
    }
    var row = document.createElement('div');
    row.className = 'field-row';
    row.style.flexDirection = 'column';
    row.style.alignItems = 'flex-start';
    serverConfigFields.appendChild(row);
    window.PlexLink.attach(row, {
        getTokenInput: function() { return document.getElementById('PLEX_TOKEN'); }
    });
}

// Advanced parameters are grouped into collapsible sections so the long, flat
// list is navigable. Each section is just an ordered list of field names; any
// advanced field not listed here falls into the catch-all "Other parameters"
// section, so newly added config keys stay visible instead of being silently
// dropped. This is purely presentational ordering - the values still
// round-trip through the form exactly as before.
var ADVANCED_SECTIONS = [
    {
        title: 'Audio Analysis',
        items: [
            'NUM_RECENT_ALBUMS', 'TOP_N_MOODS', 'ANALYSIS_MONITOR_DB_INTERVAL',
            'ANALYSIS_STALL_TIMEOUT_MINUTES', 'ANALYSIS_MAX_STALL_GIVE_UPS',
            'CLAP_PYTHON_MULTITHREADS', 'PER_SONG_MODEL_RELOAD',
            'MUSICNN_BATCH_SIZE'
        ]
    },
    {
        title: 'Catalogue Identity & Chromaprint',
        items: [
            'CATALOGUE_ID_SCHEME_VERSION', 'CHROMAPRINT_COLLECTION_ENABLED',
            'CHROMAPRINT_GATE_ENABLED', 'CHROMAPRINT_MATCH_THRESHOLD'
        ]
    },
    {
        title: 'Clustering & Playlist Generation',
        items: [
            'ENABLE_CLUSTERING_EMBEDDINGS', 'CLUSTER_ALGORITHM', 'MAX_SONGS_PER_CLUSTER',
            'MAX_SONGS_PER_ARTIST', 'MAX_DISTANCE', 'CLUSTERING_RUNS', 'TOP_N_CLUSTERING_PLAYLIST',
            'MIN_PLAYLIST_SIZE_FOR_TOP_N', 'USE_GPU_CLUSTERING', 'CLUSTERING_CLEANING',
            'CLUSTERING_SUBSET_SONGS', 'CLUSTERING_EARLY_STOP_BATCHES',
            'CLUSTERING_STALL_TIMEOUT_MINUTES', 'CLUSTERING_MAX_STALL_GIVE_UPS'
        ]
    },
    {
        title: 'Clustering Auto-Calibration',
        items: [
            'CLUSTERING_AUTO_CALIBRATION', 'CLUSTERING_MAX_PLAYLIST_SONGS',
            'CLUSTERING_CALIBRATION_MAX_TRIES'
        ]
    },
    {
        title: 'Clustering Algorithm Ranges',
        items: [
            'NUM_CLUSTERS_MIN', 'NUM_CLUSTERS_MAX',
            'DBSCAN_EPS_MIN', 'DBSCAN_EPS_MAX', 'DBSCAN_MIN_SAMPLES_MIN', 'DBSCAN_MIN_SAMPLES_MAX',
            'GMM_N_COMPONENTS_MIN', 'GMM_N_COMPONENTS_MAX', 'GMM_COVARIANCE_TYPE',
            'SPECTRAL_N_CLUSTERS_MIN', 'SPECTRAL_N_CLUSTERS_MAX', 'SPECTRAL_N_NEIGHBORS',
            'PCA_COMPONENTS_MIN', 'PCA_COMPONENTS_MAX'
        ]
    },
    {
        title: 'Clustering Evolutionary Search',
        items: [
            'TOP_N_ELITES', 'EXPLOITATION_START_FRACTION', 'EXPLOITATION_PROBABILITY_CONFIG',
            'MUTATION_INT_ABS_DELTA', 'MUTATION_FLOAT_ABS_DELTA', 'MUTATION_KMEANS_COORD_FRACTION'
        ]
    },
    {
        title: 'Clustering Scoring Weights',
        items: [
            'TOP_K_MOODS_FOR_PURITY_CALCULATION', 'SCORE_WEIGHT_DIVERSITY', 'SCORE_WEIGHT_PURITY',
            'SCORE_WEIGHT_OTHER_FEATURE_DIVERSITY', 'SCORE_WEIGHT_OTHER_FEATURE_PURITY',
            'SCORE_WEIGHT_SILHOUETTE', 'SCORE_WEIGHT_DAVIES_BOULDIN', 'SCORE_WEIGHT_CALINSKI_HARABASZ'
        ]
    },
    {
        title: 'Clustering Stratified Sampling',
        items: [
            'MIN_SONGS_PER_GENRE_FOR_STRATIFICATION', 'STRATIFIED_SAMPLING_TARGET_PERCENTILE',
            'SAMPLING_PERCENTAGE_CHANGE_PER_RUN'
        ]
    },
    {
        title: 'Similarity & IVF Index',
        items: [
            'SIMILARITY_ELIMINATE_DUPLICATES_DEFAULT', 'SIMILARITY_RADIUS_DEFAULT', 'INSTRUMENTAL_FILTER_DEFAULT', 'IVF_METRIC',
            'IVF_NPROBE', 'IVF_RERANK_OVERFETCH', 'IVF_NLIST_MAX', 'IVF_STORAGE_DTYPE',
            'IVF_TRAIN_POINTS_PER_CELL', 'IVF_MAX_CELL_MB',
            'IVF_MAX_PART_SIZE_MB', 'IVF_QUERY_CACHE_MB', 'IVF_READ_BATCH_CELLS', 'IVF_GLOBAL_CACHE_MB',
            'IVF_PRELOAD_ALL', 'IVF_GLOBAL_CACHE_IDLE_SECONDS', 'IVF_RESULT_CACHE_SECONDS',
            'IVF_RESULT_CACHE_MAX', 'IVF_MAX_DISTANCE_NPROBE', 'IVF_DISK_CACHE_ENABLED',
            'IVF_DISK_CACHE_IDLE_SECONDS', 'IVF_LAZY_LOAD_RETRY_SECONDS', 'INDEX_BUILD_WORKERS'
        ]
    },
    {
        title: 'Duplicate & Mood Filtering',
        items: [
            'DUPLICATE_DISTANCE_THRESHOLD_COSINE', 'DUPLICATE_DISTANCE_THRESHOLD_EUCLIDEAN',
            'DUPLICATE_DISTANCE_THRESHOLD_COSINE_LYRICS',
            'DUPLICATE_DISTANCE_THRESHOLD_COSINE_LYRICS_TEXT',
            'DUPLICATE_DISTANCE_THRESHOLD_COSINE_LYRICS_AXIS',
            'DUPLICATE_DISTANCE_THRESHOLD_HYPERBOLIC',
            'DUPLICATE_DISTANCE_THRESHOLD_COSINE_CLAP',
            'DUPLICATE_DISTANCE_THRESHOLD_NEURAL_FINGERPRINT',
            'DUPLICATE_DISTANCE_CHECK_LOOKBACK',
            'MOOD_SIMILARITY_THRESHOLD', 'MOOD_SIMILARITY_ENABLE', 'MOOD_SCORE_MATCH_THRESHOLD'
        ]
    },
    {
        title: 'Song Path',
        items: [
            'PATH_DISTANCE_METRIC', 'PATH_DEFAULT_LENGTH', 'PATH_FIX_SIZE'
        ]
    },
    {
        title: 'Song Alchemy',
        items: [
            'ALCHEMY_DEFAULT_N_RESULTS', 'ALCHEMY_MAX_N_RESULTS', 'ALCHEMY_TEMPERATURE'
        ]
    },
    {
        title: 'Hyperbolic Explorer',
        items: [
            'HYPERBOLIC_DEFAULT_LIMIT', 'HYPERBOLIC_RADIAL_SPREAD',
            'HYPERBOLIC_CANDIDATE_OVERFETCH', 'HYPERBOLIC_RADIUS_SCALE',
            'HYPERBOLIC_RADIUS_PERCENTILE', 'HYPERBOLIC_TARGET_LEAF_SIZE',
            'HYPERBOLIC_MIN_CLUSTER_SIZE', 'HYPERBOLIC_TREE_WARMUP_DURATION',
            'HYPERBOLIC_JOURNEY_DEFAULT_LENGTH',
            'HYPERBOLIC_JOURNEY_ANCESTRY_DIVE', 'HYPERBOLIC_JOURNEY_PATH_SAMPLES',
            'HYPERBOLIC_INDEX_CACHE_MB',
            'HYPERBOLIC_JOURNEY_CANDIDATES_PER_STEP'
        ]
    },
    {
        title: 'Sonic Fingerprint',
        items: [
            'SONIC_FINGERPRINT_TOP_N_SONGS', 'SONIC_FINGERPRINT_MAX_SONGS_PER_ALBUM',
            'SONIC_FINGERPRINT_NEIGHBORS', 'SONIC_FINGERPRINT_CRON_PLAYLIST_NAME'
        ]
    },
    {
        title: 'Album Creation',
        items: [
            'ALBUM_CREATION_TRACKS', 'ALBUM_CREATION_MUSICNN_SHARE', 'ALBUM_CREATION_COHESION',
            'ALBUM_CREATION_LYRIC_SHARE', 'ALBUM_OF_THE_WEEK_PLAYLIST_NAME'
        ]
    },
    {
        title: 'Song Player',
        items: [
            'SONG_DEMO_SECONDS'
        ]
    },
    {
        title: 'Lyrics & SemGrove Search',
        items: [
            'LYRICS_API_ENABLE', 'LYRICS_MUSICNN_SKIP',
            'MUSICSERVER_LYRICS_TIMEOUT', 'VAD_VOICE_RECOGNITION', 'LYRICS_ASR_BEAM_SIZE',
            'LYRICS_ASR_MIN_AVG_LOGPROB', 'LYRICS_ASR_NON_ENGLISH_MIN_LOGPROB',
            'LYRICS_MIN_CHARS_FOR_EMBEDDING', 'LYRICS_TEXT_MAX_COMPRESSION_RATIO',
            'LYRICS_LANG_CONFIDENCE_MIN', 'LYRICS_CJK_SCRIPT_MIN_RATIO', 'LYRICS_GTE_WARMUP_DURATION',
            'SEM_GROVE_WEIGHT_LYRICS', 'SEM_GROVE_WEIGHT_AUDIO'
        ]
    },
    {
        title: 'AI Provider & Playlist Naming',
        items: [
            'AI_MODEL_PROVIDER', 'AI_REQUEST_TIMEOUT_SECONDS', 'MAX_SONGS_IN_AI_PROMPT',
            'OLLAMA_SERVER_URL', 'OLLAMA_MODEL_NAME', 'OPENAI_SERVER_URL', 'OPENAI_MODEL_NAME',
            'OPENAI_API_KEY', 'GEMINI_API_KEY', 'GEMINI_MODEL_NAME', 'MISTRAL_API_KEY',
            'MISTRAL_MODEL_NAME', 'CLUSTER_NAMING_AI_HISTORY', 'PLAYLIST_NAME_HISTORY_ROUNDS'
        ]
    },
    {
        title: 'Instant Playlist & AI Tool-Calling',
        items: [
            'INSTANT_PLAYLIST_DEFAULT_N_RESULTS', 'INSTANT_PLAYLIST_MAX_N_RESULTS',
            'INSTANT_PLAYLIST_MAX_INPUT_CHARS', 'MAX_SONGS_PER_ARTIST_PLAYLIST', 'PLAYLIST_ENERGY_ARC', 'AI_MAX_TOOL_CALLS',
            'AI_TOOLCALL_TEMPERATURE', 'AI_TOOLCALL_TOP_P', 'AI_TOOLCALL_TOP_K',
            'AI_TOOLCALL_MIN_P', 'AI_TOOLCALL_NUM_PREDICT'
        ]
    },
    {
        title: 'Cleaning & Scheduled Tasks',
        items: [
            'CLEANING_SAFETY_LIMIT', 'CLEANING_CATALOGUE',
            'CRON_RETRY_MAX_MINUTES', 'CRON_RETRY_INTERVAL_MINUTES'
        ]
    },
    {
        title: 'Plugin System',
        items: [
            'PLUGINS_ENABLED', 'PLUGIN_DEFAULT_REPO_URL', 'PLUGIN_MAX_DOWNLOAD_MB',
            'PLUGIN_ALLOW_PIP', 'PLUGIN_HTTP_CONNECT_TIMEOUT', 'PLUGIN_HTTP_READ_TIMEOUT',
            'PLUGIN_HTTP_RETRIES', 'PLUGIN_HTTP_BACKOFF', 'PLUGIN_HTTP_FORCE_IPV4',
            'PLUGIN_CATALOG_FETCH_WORKERS', 'PLUGIN_CATALOG_CACHE_TTL',
            'PLUGIN_CATALOG_REFRESH_INTERVAL', 'PLUGIN_BOOT_DB_WAIT_SECONDS',
            'PLUGIN_BOOT_DB_WAIT_INTERVAL'
        ]
    }
];
var ADVANCED_OTHER_TITLE = 'Other parameters';

var ML_MODEL_FLAGS = ['CLAP_ENABLED', 'LYRICS_ENABLED', 'LYRICS_ASR_ENABLE', 'NEURAL_FINGERPRINT_ENABLED', 'SMART_FADE_ADVANCED'];
var SMART_FADE_FLAGS = [
    'SMART_FADE_BEAT_MIX_ENABLED', 'SMART_FADE_BEAT_RISE_ENABLED', 'SMART_FADE_PERCUSSION_MIX_ENABLED',
    'SMART_FADE_EQ_BLEND_ENABLED', 'SMART_FADE_FILTER_RISE_ENABLED', 'SMART_FADE_VOCAL_HANDOFF_ENABLED'
];
var SMART_FADE_TUNING = [
    'SMART_FADE_END_MARGIN_SECONDS', 'SMART_FADE_SEARCH_SECONDS', 'SMART_FADE_ENERGY_DROP_DB',
    'SMART_FADE_RECOVER_SECONDS', 'SMART_FADE_END_RECOVER_SECONDS', 'SMART_FADE_ENTRY_LIMIT_SECONDS',
    'SMART_FADE_VOCAL_MIX_SECONDS', 'SMART_FADE_VOCAL_DUCK_DB', 'SMART_FADE_VOCAL_TAIL_DB',
    'SMART_FADE_LEVEL_CACHE_SIZE', 'SMART_FADE_IDLE_SECONDS', 'SMART_FADE_DJUSTIFY'
];

function normalizeFlagValue(raw, fallback) {
    var text = String(raw === undefined || raw === null ? '' : raw).trim().toLowerCase();
    if (text === '1' || text === 'true' || text === 'yes' || text === 'on') {
        return 'true';
    }
    if (text === '0' || text === 'false' || text === 'no' || text === 'off') {
        return 'false';
    }
    return fallback;
}

function modelSwitchFor(flag) {
    return document.querySelector('#ml-models-section input[type="checkbox"][data-flag="' + flag + '"]');
}

function smartFadeSwitchFor(flag) {
    return document.querySelector('#smart-fade-config input[type="checkbox"][data-flag="' + flag + '"]');
}

function updateSmartFadeAvailability() {
    var neural = modelSwitchFor('NEURAL_FINGERPRINT_ENABLED');
    var neuralOn = !!(neural && neural.checked);
    document.querySelectorAll('#smart-fade-config .ml-model-row').forEach(function(row) {
        var checkbox = row.querySelector('input[type="checkbox"][data-flag]');
        if (checkbox) {
            checkbox.disabled = !neuralOn;
        }
        row.classList.toggle('is-locked', !neuralOn || !checkbox);
    });
    document.querySelectorAll('#smart-fade-fields input, #smart-fade-fields select').forEach(function(input) {
        input.disabled = !neuralOn;
    });
    var note = document.getElementById('smart-fade-needs-neural');
    if (note) {
        note.hidden = neuralOn;
    }
}

function updateInstrumentalDefaultAvailability() {
    var select = document.getElementById('INSTRUMENTAL_FILTER_DEFAULT');
    if (!select) {
        return;
    }
    var clap = modelSwitchFor('CLAP_ENABLED');
    var lyrics = modelSwitchFor('LYRICS_ENABLED');
    select.disabled = !(clap && clap.checked && lyrics && lyrics.checked);
}

function updateModelSwitchDependencies() {
    updateSmartFadeAvailability();
    updateInstrumentalDefaultAvailability();
    var neural = modelSwitchFor('NEURAL_FINGERPRINT_ENABLED');
    var advanced = modelSwitchFor('SMART_FADE_ADVANCED');
    if (neural && advanced) {
        var neuralOn = neural.checked;
        advanced.disabled = !neuralOn;
        advanced.closest('.ml-model-row')?.classList.toggle('is-locked', !neuralOn);
    }
    var lyrics = modelSwitchFor('LYRICS_ENABLED');
    var whisper = modelSwitchFor('LYRICS_ASR_ENABLE');
    if (!lyrics || !whisper) {
        return;
    }
    var lyricsOn = lyrics.checked;
    whisper.disabled = !lyricsOn;
    whisper.closest('.ml-model-row')?.classList.toggle('is-locked', !lyricsOn);
}

function renderModelSwitches(fields) {
    loadFlagSwitches(ML_MODEL_FLAGS, modelSwitchFor, fields);
    updateModelSwitchDependencies();
}

function renderSmartFadeSwitches(fields) {
    loadFlagSwitches(SMART_FADE_FLAGS, smartFadeSwitchFor, fields);
    var tuning = document.getElementById('smart-fade-fields');
    if (tuning) {
        tuning.innerHTML = '';
        renderAdvancedSection(tuning, 'Fine tuning', SMART_FADE_TUNING, fieldsByName(fields), {});
    }
    updateSmartFadeAvailability();
}

function fieldsByName(fields) {
    var byName = {};
    (fields || []).forEach(function(field) {
        if (field && field.name) {
            byName[field.name] = field;
        }
    });
    return byName;
}

function loadFlagSwitches(flags, switchFor, fields) {
    var byName = fieldsByName(fields);
    flags.forEach(function(flag) {
        var hidden = document.getElementById(flag);
        var checkbox = switchFor(flag);
        if (!hidden || !checkbox) {
            return;
        }
        var field = byName[flag];
        var shipped = normalizeFlagValue(hidden.defaultValue, 'true');
        var fallback = field ? normalizeFlagValue(field.default, shipped) : shipped;
        var current = field ? normalizeFlagValue(field.value, fallback) : fallback;
        hidden.value = current;
        hidden.dataset.originalValue = current;
        checkbox.checked = current === 'true';
    });
}

var MODEL_COVERAGE_LABELS = ['No index yet', 'Just started', 'Partial', 'More than half', 'Most songs', 'Ready'];
var MODEL_COVERAGE_FLAGS = {
    'musicnn': null,
    'clap': 'CLAP_ENABLED',
    'lyrics': 'LYRICS_ENABLED',
    'neural-fingerprint': 'NEURAL_FINGERPRINT_ENABLED'
};
var modelCoverageLevels = {};

function renderModelCoverage(levels) {
    modelCoverageLevels = levels && typeof levels === 'object' ? levels : {};
    document.querySelectorAll('#ml-models-section .ml-model-coverage').forEach(function(bar) {
        var model = bar.dataset.coverage;
        var level = modelCoverageLevels[model];
        var flag = MODEL_COVERAGE_FLAGS[model];
        var checkbox = flag ? modelSwitchFor(flag) : null;
        var switchOn = flag ? !!(checkbox && checkbox.checked) : true;
        var known = Number.isInteger(level) && level >= 0 && level < MODEL_COVERAGE_LABELS.length;
        bar.hidden = !(known && switchOn);
        if (!known) {
            return;
        }
        bar.dataset.level = String(level);
        var label = bar.querySelector('.ml-model-coverage-label');
        if (label) {
            label.textContent = MODEL_COVERAGE_LABELS[level];
        }
    });
}

ML_MODEL_FLAGS.forEach(function(flag) {
    var checkbox = modelSwitchFor(flag);
    if (!checkbox) {
        return;
    }
    checkbox.addEventListener('change', function() {
        var hidden = document.getElementById(flag);
        if (hidden) {
            hidden.value = checkbox.checked ? 'true' : 'false';
        }
        updateModelSwitchDependencies();
        renderModelCoverage(modelCoverageLevels);
    });
});

SMART_FADE_FLAGS.forEach(function(flag) {
    var checkbox = smartFadeSwitchFor(flag);
    if (!checkbox) {
        return;
    }
    checkbox.addEventListener('change', function() {
        var hidden = document.getElementById(flag);
        if (hidden) {
            hidden.value = checkbox.checked ? 'true' : 'false';
        }
    });
});

var modelDetailsToggles = Array.prototype.slice.call(
    document.querySelectorAll('#ml-models-section .ml-model-details-toggle')
);

function setModelDetailsOpen(button, open) {
    var panel = document.getElementById(button.getAttribute('aria-controls') || '');
    if (!panel) {
        return;
    }
    button.setAttribute('aria-expanded', open ? 'true' : 'false');
    panel.hidden = !open;
}

modelDetailsToggles.forEach(function(button) {
    button.addEventListener('click', function() {
        var open = button.getAttribute('aria-expanded') === 'true';
        modelDetailsToggles.forEach(function(other) {
            setModelDetailsOpen(other, false);
        });
        setModelDetailsOpen(button, !open);
    });
});

function buildAdvancedFieldRow(field) {
    var secret = false;
    if (field.secret) {
        secret = true;
    }
    if (field.name.indexOf('_API_KEY') !== -1) {
        secret = true;
    }
    var fieldConfig = {
        name: field.name,
        label: field.name,
        placeholder: field.default ? field.default : '',
        type: field.type === 'bool' ? 'boolean' : field.type,
        inputType: 'text',
        secret: secret,
        has_value: field.has_value,
        options: Array.isArray(field.options) ? field.options : null,
        originalValue: originalValues[field.name] !== undefined ? originalValues[field.name] : (field.value || '')
    };
    return createInputField(fieldConfig, field.value);
}

function renderAdvancedSection(container, title, items, byName, consumed) {
    var body = document.createDocumentFragment();
    var count = 0;
    items.forEach(function(name) {
        var field = byName[name];
        if (!field || consumed[name]) {
            return;
        }
        body.appendChild(buildAdvancedFieldRow(field));
        consumed[name] = true;
        count += 1;
    });
    if (count === 0) {
        return;
    }
    var details = document.createElement('details');
    details.className = 'advanced-section';
    var summary = document.createElement('summary');
    summary.textContent = title + ' (' + count + ')';
    details.appendChild(summary);
    details.appendChild(body);
    container.appendChild(details);
}

function setAllAdvancedSections(open) {
    var sections = advancedFields.querySelectorAll('details.advanced-section');
    Array.prototype.forEach.call(sections, function(section) {
        section.open = open;
    });
}

function renderAdvancedFields(fields) {
    advancedFields.innerHTML = '';
    if (!fields) {
        return;
    }
    var byName = fieldsByName(fields);
    var consumed = {};
    ADVANCED_SECTIONS.forEach(function(section) {
        renderAdvancedSection(advancedFields, section.title, section.items, byName, consumed);
    });
    // Catch-all for any advanced field not claimed by a named section, in the
    // order the server returned them (alphabetical).
    var leftovers = fields.filter(function(field) {
        return field && field.name && !consumed[field.name];
    }).map(function(field) {
        return field.name;
    });
    if (leftovers.length) {
        renderAdvancedSection(advancedFields, ADVANCED_OTHER_TITLE, leftovers, byName, consumed);
    }
}

function loadSetupData() {
    fetch('/api/setup').then(function(response) {
        if (!response.ok) {
            return response.json().catch(function() { return null; }).then(function(body) {
                var fallback = 'HTTP ' + response.status;
                throw new Error(typeof apiErrorText === 'function' ? apiErrorText(body, fallback) : fallback);
            });
        }
        return response.json();
    }).then(function(data) {
        hasAdminUser = !!data.has_admin_user;
        var basicData = {};
        var secretHasValue = {};
        data.basic_fields.forEach(function(item) {
            basicData[item.name] = item.value;
            if (item.secret) {
                secretHasValue[item.name] = item.has_value;
            }
        });
        serverSecretHasValue = secretHasValue;
        var advancedData = data.advanced_fields;
        var mediaServerSelect = document.getElementById('MEDIASERVER_TYPE');
        if (basicData.MEDIASERVER_TYPE) {
            mediaServerSelect.value = basicData.MEDIASERVER_TYPE;
        } else {
            mediaServerSelect.value = 'jellyfin';
        }
        var authEnabledSelect = document.getElementById('AUTH_ENABLED');
        if (basicData.AUTH_ENABLED) {
            authEnabledSelect.value = String(basicData.AUTH_ENABLED).toLowerCase();
        } else {
            authEnabledSelect.value = 'true';
        }
        var usernameInput = document.getElementById('AUDIOMUSE_USER');
        if (basicData.AUDIOMUSE_USER) {
            usernameInput.value = basicData.AUDIOMUSE_USER;
        } else {
            usernameInput.value = '';
        }
        var passwordInput = document.getElementById('AUDIOMUSE_PASSWORD');
        var confirmInput = document.getElementById('AUDIOMUSE_PASSWORD_CONFIRM');
        var tokenInput = document.getElementById('API_TOKEN');
        if (passwordInput && secretHasValue.AUDIOMUSE_PASSWORD) {
            passwordInput.value = '********';
            passwordInput.dataset.originalValue = '********';
            passwordInput.placeholder = '********';
        } else if (passwordInput) {
            passwordInput.value = '';
            passwordInput.dataset.originalValue = '';
        }
        if (confirmInput && secretHasValue.AUDIOMUSE_PASSWORD) {
            confirmInput.value = '********';
            confirmInput.dataset.originalValue = '********';
            confirmInput.placeholder = '********';
        } else if (confirmInput) {
            confirmInput.value = '';
            confirmInput.dataset.originalValue = '';
        }
        fillSecretOrValue(tokenInput, 'API_TOKEN', basicData, secretHasValue);
        fillSecretOrValue(document.getElementById('JWT_SECRET'), 'JWT_SECRET', basicData, secretHasValue);
        var oidcEnabledSelect = document.getElementById('OIDC_ENABLED');
        if (oidcEnabledSelect) {
            oidcEnabledSelect.value = String(basicData.OIDC_ENABLED).toLowerCase() === 'true' ? 'true' : 'false';
            oidcEnabledSelect.dataset.originalValue = oidcEnabledSelect.value;
        }
        OIDC_INPUT_IDS.forEach(function(id) {
            fillSecretOrValue(document.getElementById(id), id, basicData, secretHasValue);
        });
        ['OIDC_USER_GROUP', 'OIDC_ADMIN_GROUP'].forEach(function(id) {
            var input = document.getElementById(id);
            if (!input.value.trim()) { input.value = input.placeholder; }
        });
        var oidcVerifySelect = document.getElementById('OIDC_VERIFY_TLS');
        if (oidcVerifySelect) {
            oidcVerifySelect.value = String(basicData.OIDC_VERIFY_TLS).toLowerCase() === 'false' ? 'false' : 'true';
            oidcVerifySelect.dataset.originalValue = oidcVerifySelect.value;
        }
        oidcAutoCallbackUrl = data.oidc_callback_url || '';
        oidcAutoLogoutUrl = data.oidc_backchannel_logout_url || '';
        updateOidcCallbackDisplay();
        var visibleAdvancedData = Array.isArray(advancedData)
            ? advancedData.filter(function(f) {
                return f && f.name !== 'MUSIC_LIBRARIES' && !ML_MODEL_FLAGS.includes(f.name) && !SMART_FADE_FLAGS.includes(f.name)
                    && !SMART_FADE_TUNING.includes(f.name);
            })
            : advancedData;
        currentSelectedLibraries = splitLibraryList(data.music_libraries);
        originalValues = {};
        data.basic_fields.forEach(function(item) {
            originalValues[item.name] = item.value || '';
            if (item.secret && item.has_value && !item.value) {
                originalValues[item.name] = '********';
            }
        });
        data.advanced_fields.forEach(function(item) {
            originalValues[item.name] = item.value || '';
            if (item.secret && item.has_value && !item.value) {
                originalValues[item.name] = '********';
            }
        });
        serverValues = basicData; // keep the full current server-related values
        renderServerFields(mediaServerSelect.value, basicData, secretHasValue);
        renderAdvancedFields(visibleAdvancedData);
        renderModelSwitches(advancedData);
        renderSmartFadeSwitches(advancedData);
        renderModelCoverage(data.model_coverage);
        populateLyricsApiFields(data.lyrics_api_fields);
        populateAiPromptFields(data.ai_prompt_fields);
        updateAuthVisibility();
        // If the provider is already configured (server returned `has_value`
        // for the credential fields), auto-fetch the library list so the
        // checkbox state matches the saved MUSIC_LIBRARIES value.
        if (providerCredsHaveSavedValues(mediaServerSelect.value, secretHasValue, basicData)) {
            fetchProviderLibraries(mediaServerSelect.value);
        }
    }).catch(function(err) {
        saveFeedback.className = 'status-failure inline-feedback';
        saveFeedback.style.display = 'block';
        saveFeedback.textContent = 'Unable to load setup data (' + ((err && err.message) || 'request failed') + '). Refresh the page or check the server logs.';
    });
}

function saveCurrentServerValues() {
    var currentServerType = document.getElementById('MEDIASERVER_TYPE').value;
    var keys = ['JELLYFIN_URL', 'JELLYFIN_USER_ID', 'JELLYFIN_TOKEN', 'NAVIDROME_URL', 'NAVIDROME_USER', 'NAVIDROME_PASSWORD', 'NAVIDROME_API_KEY', 'LYRION_URL', 'EMBY_URL', 'EMBY_USER_ID', 'EMBY_TOKEN', 'PLEX_URL', 'PLEX_TOKEN'];
    keys.forEach(function(key) {
        var input = document.getElementById(key);
        if (input) {
            serverValues[key] = input.value;
        }
    });
}

function testConfigFieldsFilled() {
    var requiredFields = serverConfigFields.querySelectorAll('input[required], textarea[required], select[required]');
    if (!requiredFields.length) {
        return false;
    }
    return Array.prototype.every.call(requiredFields, function(input) {
        if (input.disabled) {
            return true;
        }
        return input.value.trim() !== '';
    });
}

function updateTestButtonState() {
    var testButton = document.getElementById('test-button');
    testButton.disabled = !testConfigFieldsFilled();
}

function updateServerFields() {
    saveCurrentServerValues();
    var serverType = document.getElementById('MEDIASERVER_TYPE').value;
    renderServerFields(serverType, serverValues, serverSecretHasValue);
    // Hide the checkbox list (it only matches the prior provider's library
    // names) but keep ``currentSelectedLibraries`` intact: it reflects the
    // *saved* MUSIC_LIBRARIES value, which is provider-agnostic in storage.
    // If the user flips back to the original provider, the next render will
    // re-check the matching names. The renderer's case-insensitive name
    // match means stale names against a new provider's libraries simply
    // miss and leave their boxes unchecked - no leakage into the save.
    hideMusicLibrariesSection();
}

function splitLibraryList(value) {
    if (!value) {
        return [];
    }
    return String(value).split(',').map(function(s) { return s.trim(); }).filter(Boolean);
}

function navidromeCredsHaveSavedValues(secretHasValue, basicData) {
    if (!basicData?.NAVIDROME_URL) {
        return false;
    }
    var hasKey = !!secretHasValue?.NAVIDROME_API_KEY;
    var hasUser = !!basicData.NAVIDROME_USER;
    var hasPass = !!secretHasValue?.NAVIDROME_PASSWORD;
    return hasKey || (hasUser && hasPass);
}

function providerCredsHaveSavedValues(serverType, secretHasValue, basicData) {
    var fields = serverFields[serverType];
    if (!fields) return false;
    if (serverType === 'navidrome') {
        return navidromeCredsHaveSavedValues(secretHasValue, basicData);
    }
    for (var i = 0; i < fields.length; i++) {
        var name = fields[i].name;
        // For secret fields the server returns has_value=true when a value is
        // stored; for non-secret it just returns the actual string.
        if (secretHasValue && secretHasValue[name]) continue;
        if (basicData && basicData[name]) continue;
        return false;
    }
    return true;
}

function hideMusicLibrariesSection() {
    if (!musicLibrariesSection) return;
    musicLibrariesSection.style.display = 'none';
    musicLibrariesList.innerHTML = '';
    currentLibraryCheckboxes = [];
    currentNoRestrictionCheckbox = null;
    if (musicLibrariesHint) musicLibrariesHint.style.display = 'none';
}

function fetchProviderLibraries(serverType, configOverride) {
    if (!musicLibrariesSection) return;
    if (!serverFields[serverType]) {
        hideMusicLibrariesSection();
        return;
    }
    var configPayload = configOverride || collectConfigFromForm(true);
    // MEDIASERVER_TYPE may be dropped by collectConfigFromForm if unchanged.
    configPayload.MEDIASERVER_TYPE = serverType;
    var librariesPayload = { config: configPayload };
    if (serverType === 'navidrome') {
        librariesPayload.navidrome_auth_mode = getNavidromeAuthMode();
    }
    fetch('/api/setup/providers/libraries', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(librariesPayload)
    }).then(function(resp) {
        return resp.json().catch(function() { return {}; }).then(function(data) {
            if (!resp.ok) {
                throw new Error(apiErrorText(data, 'Unable to list libraries (HTTP ' + resp.status + ').'));
            }
            return data;
        });
    }).then(function(data) {
        if (data.unsupported || !Array.isArray(data.libraries) || data.libraries.length === 0) {
            hideMusicLibrariesSection();
            return;
        }
        // Preserve the user's in-flight checkbox toggles across re-renders
        // (e.g. after clicking Test Connection again). Otherwise we would
        // reset to currentSelectedLibraries, which only reflects the value
        // last loaded from /api/setup.
        var selectedForRender = currentSelectedLibraries;
        var forceNoRestriction = false;
        // Track whether this is a re-render (state from a previous render
        // exists) vs the first render after page load. The "honor live UI
        // state" fallback below must only run on re-renders, otherwise an
        // empty DB selection would be treated as "user just unchecked
        // everything" and we'd uncheck the default No-restriction box.
        var isRerender = (currentLibraryCheckboxes.length > 0 || !!currentNoRestrictionCheckbox);
        if (isRerender) {
            // "No restriction" wins: render as the unrestricted state (empty list).
            if (currentNoRestrictionCheckbox && currentNoRestrictionCheckbox.checked) {
                selectedForRender = [];
                forceNoRestriction = true;
            } else {
                var checkedNames = [];
                for (var k = 0; k < currentLibraryCheckboxes.length; k++) {
                    if (currentLibraryCheckboxes[k].checked) {
                        checkedNames.push(currentLibraryCheckboxes[k].dataset.libraryName);
                    }
                }
                selectedForRender = checkedNames;
            }
        }
        renderLibraryCheckboxes(data.libraries, selectedForRender);
        // Re-render only: if the user explicitly turned No-restriction off
        // and unchecked all rows, renderLibraryCheckboxes would have
        // defaulted back to "no restriction" (stale-selection fallback).
        // Honor the live UI state instead. On the first render we want the
        // default behavior (empty saved selection → No-restriction checked).
        if (isRerender && currentNoRestrictionCheckbox && !forceNoRestriction
                && Array.isArray(selectedForRender) && selectedForRender.length === 0) {
            currentNoRestrictionCheckbox.checked = false;
            applyNoRestrictionState();
            updateMusicLibrariesHint();
        }
    }).catch(function(err) {
        // Don't block the user on list failures - the free-text value still
        // works on save (empty string = scan everything).
        hideMusicLibrariesSection();
        if (!testFeedback) return;
        var listError = 'Could not list the music libraries: ' + ((err && err.message) || 'request failed');
        if (testFeedback.style.display !== 'none' && testFeedback.textContent) {
            testFeedback.textContent = testFeedback.textContent + ' ' + listError;
        } else {
            testFeedback.className = 'status-warning inline-feedback';
            testFeedback.style.display = 'block';
            testFeedback.textContent = listError;
        }
    });
}

function renderLibraryCheckboxes(libraries, selectedNames) {
    if (!musicLibrariesList) return;
    musicLibrariesList.innerHTML = '';
    currentLibraryCheckboxes = [];
    currentNoRestrictionCheckbox = null;

    // Map saved names to lowercase for case-insensitive lookup.
    var selectedLower = {};
    var rawHasSelection = Array.isArray(selectedNames) && selectedNames.length > 0;
    if (rawHasSelection) {
        for (var i = 0; i < selectedNames.length; i++) {
            selectedLower[String(selectedNames[i]).toLowerCase()] = true;
        }
    }
    // "No restriction" = empty saved selection. Backend reads MUSIC_LIBRARIES=''
    // as "scan everything" across every media-server adapter, and new libraries
    // added later are picked up automatically.
    var noRestriction = !rawHasSelection;
    // If a saved selection exists but has no overlap with this provider's
    // libraries (e.g. names were saved for a different provider), treat it as
    // stale and fall back to "no restriction" rather than rendering all
    // unchecked which would look broken.
    if (rawHasSelection) {
        var anyMatch = false;
        for (var j = 0; j < libraries.length; j++) {
            var libName = libraries[j] && libraries[j].name ? String(libraries[j].name).toLowerCase() : '';
            var libValue = libraries[j]?.value ? String(libraries[j].value).toLowerCase() : '';
            if ((libName && selectedLower[libName]) || (libValue && selectedLower[libValue])) { anyMatch = true; break; }
        }
        if (!anyMatch) noRestriction = true;
    }

    // --- "No restriction" pseudo-row at the top ---
    var noRow = document.createElement('label');
    noRow.style.display = 'flex';
    noRow.style.alignItems = 'center';
    noRow.style.gap = '0.5rem';
    noRow.style.fontWeight = '500';
    var noCb = document.createElement('input');
    noCb.id = 'music-libraries-all';
    noCb.type = 'checkbox';
    noCb.checked = noRestriction;
    noCb.style.width = 'auto';
    noCb.style.flex = '0 0 auto';
    noCb.style.margin = '0';
    noCb.addEventListener('change', function() {
        applyNoRestrictionState();
        updateMusicLibrariesHint();
    });
    noRow.appendChild(noCb);
    noRow.appendChild(document.createTextNode('No restriction (scan all libraries, including ones added later)'));
    musicLibrariesList.appendChild(noRow);
    currentNoRestrictionCheckbox = noCb;

    libraries.forEach(function(lib, index) {
        var name = lib && lib.name ? String(lib.name) : '';
        if (!name) return;
        var value = lib.value && !selectedLower[name.toLowerCase()] ? String(lib.value) : name;
        var row = document.createElement('label');
        row.style.display = 'flex';
        row.style.alignItems = 'center';
        row.style.gap = '0.5rem';
        row.style.fontWeight = '400';
        var cb = document.createElement('input');
        cb.id = 'music-library-' + index;
        cb.type = 'checkbox';
        cb.dataset.libraryName = value;
        // When "No restriction" is on, individual rows are visually checked
        // but disabled (the user shouldn't be picking from a list that is
        // already overridden). When off, honor the saved selection.
        cb.checked = noRestriction ? false : !!selectedLower[value.toLowerCase()];
        // Override `.field-row input { width: 100% }` from setup.html - that
        // global rule would stretch each checkbox across the row and push
        // the label text to the far right.
        cb.style.width = 'auto';
        cb.style.flex = '0 0 auto';
        cb.style.margin = '0';
        cb.addEventListener('change', updateMusicLibrariesHint);
        row.appendChild(cb);
        row.appendChild(document.createTextNode(name));
        row.dataset.libraryRow = '1';
        musicLibrariesList.appendChild(row);
        currentLibraryCheckboxes.push(cb);
    });
    applyNoRestrictionState();
    musicLibrariesSection.style.display = 'flex';
    updateMusicLibrariesHint();
}

function applyNoRestrictionState() {
    // Disable per-library checkboxes (and dim their rows) whenever the
    // "No restriction" pseudo-entry is checked, so the UI matches the
    // semantics: empty MUSIC_LIBRARIES means "scan everything".
    if (!currentNoRestrictionCheckbox) return;
    var disabled = !!currentNoRestrictionCheckbox.checked;
    for (var i = 0; i < currentLibraryCheckboxes.length; i++) {
        var cb = currentLibraryCheckboxes[i];
        cb.disabled = disabled;
        if (disabled) cb.checked = false;
        if (cb.parentElement) cb.parentElement.style.opacity = disabled ? '0.5' : '1';
    }
}

function updateMusicLibrariesHint() {
    if (!musicLibrariesHint) return;
    // Hint = "you'll scan nothing": only relevant when No-restriction is OFF
    // and the user has unchecked every library row.
    var noRestriction = currentNoRestrictionCheckbox && currentNoRestrictionCheckbox.checked;
    var anyChecked = currentLibraryCheckboxes.some(function(cb) { return cb.checked; });
    musicLibrariesHint.style.display = (!noRestriction && currentLibraryCheckboxes.length > 0 && !anyChecked)
        ? 'block' : 'none';
}

function collectMusicLibrariesValue() {
    // Returns the MUSIC_LIBRARIES value to store, or null to skip writing.
    if (!currentLibraryCheckboxes.length && !currentNoRestrictionCheckbox) {
        // Section isn't rendered (provider doesn't support it, or the
        // fetch failed). Don't touch MUSIC_LIBRARIES.
        return null;
    }
    // "No restriction" → empty (= scan everything, every adapter treats this
    // as "no filter" and will include libraries added in the future).
    if (currentNoRestrictionCheckbox && currentNoRestrictionCheckbox.checked) {
        return '';
    }
    var checked = currentLibraryCheckboxes.filter(function(cb) { return cb.checked; });
    // None checked while No-restriction is OFF → still empty (scan all).
    // "Scan nothing" is a footgun and the hint already warns the user; we
    // refuse to persist that state.
    if (checked.length === 0) {
        return '';
    }
    // MUSIC_LIBRARIES is stored as a comma-separated string, so a comma in a
    // library name would corrupt the round-trip. Skip writing rather than
    // sending a poisoned value; the hint makes the case visible to the user.
    var names = checked.map(function(cb) { return cb.dataset.libraryName; });
    if (names.some(function(n) { return n.indexOf(',') !== -1; })) {
        return null;
    }
    return names.join(',');
}

function collectConfigFromForm(testMode) {
    var formData = new FormData(setupForm);
    var config = {};
    formData.forEach(function(value, key) {
        var input = document.getElementById(key);
        if (!input) {
            return;
        }
        if (!aiPromptState.loaded && AI_PROMPT_FORM_FIELDS.has(key)) {
            return;
        }
        var original = input.dataset.originalValue;
        if (!testMode) {
            if (original !== undefined && value === original) {
                return;
            }
            if (value === '' && original === undefined) {
                return;
            }
        } else {
            if (input.type === 'password' && original === '********' && value === '********') {
                return;
            }
        }
        config[key] = value;
    });
    return config;
}

function testConnection() {
    var testButton = document.getElementById('test-button');
    var passwordInput = document.getElementById('AUDIOMUSE_PASSWORD');
    var confirmInput = document.getElementById('AUDIOMUSE_PASSWORD_CONFIRM');
    var passwordValue = '';
    if (passwordInput) {
        passwordValue = passwordInput.value;
    }
    var confirmValue = '';
    if (confirmInput) {
        confirmValue = confirmInput.value;
    }
    var passwordUnchanged = (passwordValue === '********');
    if (passwordUnchanged && !confirmValue) {
        passwordUnchanged = true;
    } else {
        passwordUnchanged = false;
    }
    if (!passwordUnchanged && (passwordValue || confirmValue)) {
        if (passwordValue !== confirmValue) {
            testFeedback.className = 'status-failure inline-feedback';
            testFeedback.style.display = 'block';
            testFeedback.textContent = 'Password and confirmation do not match.';
            return;
        }
    }
    testButton.disabled = true;
    saveButton.disabled = true;
    testFeedback.className = 'status-pending inline-feedback';
    testFeedback.style.display = 'block';
    testFeedback.textContent = 'Testing connection...';
    var config = collectConfigFromForm(true);
    var payload = { config: config, test_connection: true };
    if (document.getElementById('MEDIASERVER_TYPE').value === 'navidrome') {
        payload.navidrome_auth_mode = getNavidromeAuthMode();
    }
    fetch('/api/setup', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload)
    }).then(function(resp) {
        return resp.json().catch(function() { return {}; }).then(function(data) {
            if (!resp.ok) {
                throw new Error(apiErrorText(data, 'Unable to test connection (HTTP ' + resp.status + ').'));
            }
            return data;
        });
    }).then(function(data) {
        testFeedback.className = 'status-success inline-feedback';
        testFeedback.style.display = 'block';
        var serverName = data.media_server ? data.media_server.charAt(0).toUpperCase() + data.media_server.slice(1) : 'media server';
        var count = (typeof data.probe_count === 'number') ? data.probe_count : 0;
        if (count === 1) {
            testFeedback.textContent = '✓ Connected to ' + serverName + '. 1 sample track was returned.';
        } else {
            testFeedback.textContent = '✓ Connected to ' + serverName + '. ' + count + ' sample tracks were returned.';
        }
        // Populate the library checkbox list using the same config payload
        // (so secret placeholders fall back to saved values server-side).
        var serverType = document.getElementById('MEDIASERVER_TYPE').value;
        fetchProviderLibraries(serverType, config);
    }).catch(function(err) {
        testFeedback.className = 'status-failure inline-feedback';
        testFeedback.style.display = 'block';
        testFeedback.textContent = '✕ Connection test failed: ' + err.message;
    }).finally(function() {
        testButton.disabled = false;
        saveButton.disabled = false;
    });
}

// /api/setup answers 200 even when the workers never acknowledged their restart:
// the configuration is durable and Flask restarts either way, so the save is not
// an error. The response says so with `worker_restart_acknowledged: false` plus
// the warning text to show, and that used to be dropped on the floor - the page
// said "Configuration saved" and redirected as if everything had applied. The
// warning goes in its OWN element: the countdown owns `save-feedback` and
// rewrites it every second, so anything written there is erased.
var saveRestartWarning = null;

function showSaveRestartWarning(text) {
    if (!saveRestartWarning) {
        saveRestartWarning = document.createElement('p');
        saveRestartWarning.id = 'save-restart-warning';
        saveRestartWarning.className = 'inline-feedback status-pending';
        saveRestartWarning.style.margin = '0.5rem 0 0';
        saveRestartWarning.style.width = '100%';
        saveFeedback.parentNode.insertBefore(saveRestartWarning, saveFeedback.nextSibling);
    }
    saveRestartWarning.textContent = text;
    saveRestartWarning.style.display = 'block';
}

setupForm.addEventListener('submit', function(event) {
    event.preventDefault();
    saveButton.disabled = true;
    saveFeedback.style.display = 'none';
    if (saveRestartWarning) {
        saveRestartWarning.style.display = 'none';
    }
    var passwordInput = document.getElementById('AUDIOMUSE_PASSWORD');
    var confirmInput = document.getElementById('AUDIOMUSE_PASSWORD_CONFIRM');
    var passwordValue = '';
    if (passwordInput) {
        passwordValue = passwordInput.value;
    }
    var confirmValue = '';
    if (confirmInput) {
        confirmValue = confirmInput.value;
    }
    var passwordUnchanged = (passwordValue === '********');
    if (passwordUnchanged && !confirmValue) {
        passwordUnchanged = true;
    } else {
        passwordUnchanged = false;
    }
    if (!passwordUnchanged && (passwordValue || confirmValue)) {
        if (passwordValue !== confirmValue) {
            saveFeedback.className = 'status-failure inline-feedback';
            saveFeedback.style.display = 'block';
            saveFeedback.textContent = 'Password and confirmation do not match.';
            saveButton.disabled = false;
            return;
        }
    }
    var config = collectConfigFromForm();
    var mlValue = collectMusicLibrariesValue();
    if (mlValue !== null) {
        config.MUSIC_LIBRARIES = mlValue;
    }
    var payload = { config: config };
    var oidcSecret = document.getElementById('OIDC_CLIENT_SECRET');
    if (!oidcSecret.disabled && oidcSecret.dataset.originalValue === '********' && oidcSecret.value === '') {
        payload.clear_oidc_client_secret = true;
    }
    if (document.getElementById('MEDIASERVER_TYPE').value === 'navidrome') {
        payload.navidrome_auth_mode = getNavidromeAuthMode();
    }
    var saved = fetch('/api/setup', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload)
    }).then(function(resp) {
        return resp.json().catch(function() { return null; }).then(function(data) {
            if (!resp.ok || !data) {
                var saveError = new Error(apiErrorText(data, 'Unable to save configuration (HTTP ' + resp.status + ').'));
                saveError.detail = data && data.error;
                throw saveError;
            }
            return data;
        });
    });

    // Started HERE, not in the success handler: /api/setup is held open for the
    // whole worker restart, so counting down only once it answered meant the page
    // froze and the countdown appeared when there was nothing left to wait for.
    saveFeedback.className = 'status-success inline-feedback';
    saveFeedback.style.display = 'block';
    window.AudioMuseRestart.waitAndGo({
        element: saveFeedback,
        prefix: 'Configuration saved.',
        target: '/',
        until: saved
    });

    saved.then(function(data) {
        if (data && data.worker_restart_acknowledged === false) {
            showSaveRestartWarning(
                data.warning
                || 'The workers did not confirm their restart. Check the service logs.'
            );
        }
    }).catch(function(err) {
        saveFeedback.className = 'status-failure inline-feedback';
        saveFeedback.style.display = 'block';
        var message = err.message || 'Unable to save configuration.';
        var detail = err.detail || message;
        if (detail === 'Forbidden' || detail === 'Setup required' || detail === 'Auth not configured') {
            message = 'Error saving configuration. Please refresh the page and try again.';
        } else if (!message.toLowerCase().includes('refresh')) {
            message = message + ' Please refresh the page or check the server logs.';
        }
        saveFeedback.textContent = '✕ ' + message;
    }).finally(function() {
        saveButton.disabled = false;
    });
});

document.getElementById('test-button').addEventListener('click', testConnection);
serverConfigFields.addEventListener('input', updateTestButtonState);
document.getElementById('MEDIASERVER_TYPE').addEventListener('change', updateServerFields);
document.getElementById('AUTH_ENABLED').addEventListener('change', updateAuthVisibility);
document.getElementById('OIDC_ENABLED').addEventListener('change', updateAuthVisibility);
document.getElementById('OIDC_REDIRECT_URI').addEventListener('input', updateOidcCallbackDisplay);
document.getElementById('oidc-copy-callback').addEventListener('click', function() {
    void copyOidcUrl('oidc-callback-url', 'oidc-copy-feedback', 'Redirect URL');
});
document.getElementById('oidc-copy-logout').addEventListener('click', function() {
    void copyOidcUrl('oidc-logout-url', 'oidc-logout-copy-feedback', 'Logout URL');
});
document.getElementById('oidc-test-button').addEventListener('click', testOidcProvider);
['OIDC_ISSUER_URL', 'OIDC_CA_CERT', 'OIDC_VERIFY_TLS', 'OIDC_ENABLED', 'AUTH_ENABLED'].forEach(function(id) {
    document.getElementById(id).addEventListener('input', invalidateOidcTest);
});

// Advisory-only admin password length recommendation (never blocks saving).
const RECOMMENDED_ADMIN_PASSWORD_LENGTH = 15;
function updateAdminPasswordHint() {
    const input = document.getElementById('AUDIOMUSE_PASSWORD');
    const hint = document.getElementById('admin-password-hint');
    if (!input || !hint) { return; }
    const value = input.value;
    if (value && value !== '********' && value.length < RECOMMENDED_ADMIN_PASSWORD_LENGTH) {
        hint.textContent = 'For better security we recommend at least ' + RECOMMENDED_ADMIN_PASSWORD_LENGTH + ' characters. You can still save a shorter password.';
        hint.style.display = 'block';
    } else {
        hint.style.display = 'none';
    }
}
const adminPasswordInput = document.getElementById('AUDIOMUSE_PASSWORD');
if (adminPasswordInput) {
    adminPasswordInput.addEventListener('input', updateAdminPasswordHint);
}

var advancedExpandAll = document.getElementById('advanced-expand-all');
if (advancedExpandAll) {
    advancedExpandAll.addEventListener('click', function() { setAllAdvancedSections(true); });
}
var advancedCollapseAll = document.getElementById('advanced-collapse-all');
if (advancedCollapseAll) {
    advancedCollapseAll.addEventListener('click', function() { setAllAdvancedSections(false); });
}

// ---------------------------------------------------------------------------
// AI Prompt section - clustering naming style and full-title prompt
// ---------------------------------------------------------------------------
var AI_PROMPT_FORM_FIELDS = new Set(['AI_NAMING_PROMPT_MODE', 'AI_NAMING_TITLE_PROMPT']);
var AI_PROMPT_POLL_MS = 1500;
var AI_PROMPT_MAX_POLL_FAILURES = 10;
var AI_PROMPT_POLL_GAVE_UP_MESSAGE = 'Lost track of the preview status. Click Preview titles to check it again.';
var aiPromptState = {loaded: false, defaultTitlePrompt: '', pollTimer: null, taskId: null, pollFailures: 0};

function aiPromptMode() {
    var select = document.getElementById('AI_NAMING_PROMPT_MODE');
    return select?.value === 'title' ? 'title' : 'concept';
}

function updateAiPromptMode() {
    var isTitle = aiPromptMode() === 'title';
    var conceptHelp = document.getElementById('ai-prompt-concept-help');
    var titleHelp = document.getElementById('ai-prompt-title-help');
    var titlePanel = document.getElementById('ai-prompt-title-panel');
    if (conceptHelp) { conceptHelp.style.display = isTitle ? 'none' : ''; }
    if (titleHelp) { titleHelp.style.display = isTitle ? '' : 'none'; }
    if (titlePanel) { titlePanel.style.display = isTitle ? '' : 'none'; }
}

function resetAiPromptToDefault() {
    var area = document.getElementById('AI_NAMING_TITLE_PROMPT');
    if (!area || !aiPromptState.defaultTitlePrompt) { return; }
    area.value = aiPromptState.defaultTitlePrompt;
    try { delete area.dataset.originalValue; } catch (_) { area.dataset.originalValue = undefined; }
}

function renderAiPromptPreview(state) {
    var status = document.getElementById('ai-prompt-preview-status');
    var list = document.getElementById('ai-prompt-preview-titles');
    var button = document.getElementById('ai-prompt-preview-start');
    var stop = document.getElementById('ai-prompt-preview-stop');
    if (!status || !list || !state || state.status === 'idle') {
        if (stop) { stop.style.display = 'none'; }
        if (button) { button.disabled = false; }
        aiPromptState.taskId = null;
        if (status && state && state.status === 'idle') { status.style.display = 'none'; }
        return;
    }
    var running = state.status === 'running';
    aiPromptState.taskId = state.task_id || null;
    if (button) { button.disabled = running; }
    if (stop) {
        stop.style.display = running && aiPromptState.taskId ? '' : 'none';
        stop.disabled = false;
    }
    status.style.display = 'block';
    var statusClass = state.status === 'done' ? 'status-success' : 'status-failure';
    status.className = (running ? 'status-pending' : statusClass)
        + ' inline-feedback';
    var progress = running && state.total ? ' (' + state.done + ' of ' + state.total + ')' : '';
    status.textContent = (state.message || '') + progress;
    var titles = state.titles || [];
    list.innerHTML = '';
    titles.forEach(function(entry) {
        var item = document.createElement('li');
        var name = document.createElement('strong');
        name.textContent = entry.title;
        var meta = document.createElement('span');
        meta.className = 'ai-prompt-title-meta';
        meta.textContent = entry.song_count + ' songs'
            + (entry.tag_name_kept ? ', no AI title so the tag name is kept' : '');
        item.title = (entry.sample || []).join('\n');
        item.appendChild(name);
        item.appendChild(meta);
        list.appendChild(item);
    });
    list.style.display = titles.length ? '' : 'none';
}

function showAiPromptPreviewError(message) {
    var status = document.getElementById('ai-prompt-preview-status');
    if (!status) { return; }
    status.style.display = 'block';
    status.className = 'status-failure inline-feedback';
    status.textContent = message;
}

function readAiPromptResponse(response) {
    return response.json().catch(function() { return {}; }).then(function(body) {
        return {ok: response.ok, code: response.status, body: body || {}};
    });
}

function releaseAiPromptPreview(message) {
    var button = document.getElementById('ai-prompt-preview-start');
    var stop = document.getElementById('ai-prompt-preview-stop');
    if (button) { button.disabled = false; }
    if (stop) { stop.style.display = 'none'; }
    showAiPromptPreviewError(message);
}

function pollAiPromptPreview() {
    if (aiPromptState.pollTimer) {
        clearTimeout(aiPromptState.pollTimer);
        aiPromptState.pollTimer = null;
    }
    fetch('/api/setup/ai-prompt/preview').then(readAiPromptResponse).then(function(result) {
        if (!result.ok || !result.body.status) {
            aiPromptState.pollFailures += 1;
            showAiPromptPreviewError(apiErrorText(result.body, 'Could not read the preview status.'));
            if (aiPromptState.pollFailures < AI_PROMPT_MAX_POLL_FAILURES) {
                aiPromptState.pollTimer = setTimeout(pollAiPromptPreview, AI_PROMPT_POLL_MS * 2);
            } else {
                releaseAiPromptPreview(AI_PROMPT_POLL_GAVE_UP_MESSAGE);
            }
            return;
        }
        aiPromptState.pollFailures = 0;
        renderAiPromptPreview(result.body);
        if (result.body.status === 'running') {
            aiPromptState.pollTimer = setTimeout(pollAiPromptPreview, AI_PROMPT_POLL_MS);
        }
    }).catch(function() {
        aiPromptState.pollFailures += 1;
        if (aiPromptState.pollFailures < AI_PROMPT_MAX_POLL_FAILURES) {
            aiPromptState.pollTimer = setTimeout(pollAiPromptPreview, AI_PROMPT_POLL_MS * 2);
        } else {
            releaseAiPromptPreview(AI_PROMPT_POLL_GAVE_UP_MESSAGE);
        }
    });
}

function startAiPromptPreview() {
    var area = document.getElementById('AI_NAMING_TITLE_PROMPT');
    var status = document.getElementById('ai-prompt-preview-status');
    var button = document.getElementById('ai-prompt-preview-start');
    if (!status || button?.disabled) { return; }
    if (button) { button.disabled = true; }
    status.style.display = 'block';
    status.className = 'status-pending inline-feedback';
    status.textContent = 'Starting the preview...';
    fetch('/api/setup/ai-prompt/preview', {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({mode: aiPromptMode(), instructions: area ? area.value : ''})
    }).then(readAiPromptResponse).then(function(result) {
        if (!result.ok) {
            if (button) { button.disabled = false; }
            showAiPromptPreviewError(apiErrorText(result.body, 'The preview could not start.'));
            if (result.body.preview_running) {
                aiPromptState.pollFailures = 0;
                pollAiPromptPreview();
            }
            return;
        }
        aiPromptState.pollFailures = 0;
        renderAiPromptPreview(result.body);
        pollAiPromptPreview();
    }).catch(function() {
        if (button) { button.disabled = false; }
        showAiPromptPreviewError('The preview request failed. Check that the app is still running.');
    });
}

function stopAiPromptPreview() {
    var stop = document.getElementById('ai-prompt-preview-stop');
    if (!aiPromptState.taskId || stop?.disabled) { return; }
    if (stop) { stop.disabled = true; }
    fetch('/api/cancel/' + encodeURIComponent(aiPromptState.taskId), {method: 'POST'})
        .then(readAiPromptResponse)
        .then(function(result) {
            if (!result.ok) {
                if (stop) { stop.disabled = false; }
                showAiPromptPreviewError(apiErrorText(result.body, 'Could not stop the preview.'));
                return;
            }
            aiPromptState.pollFailures = 0;
            pollAiPromptPreview();
        })
        .catch(function() {
            if (stop) { stop.disabled = false; }
            showAiPromptPreviewError('Could not stop the preview. Check that the app is still running.');
        });
}

function populateAiPromptFields(promptData) {
    if (!promptData) { return; }
    var select = document.getElementById('AI_NAMING_PROMPT_MODE');
    if (select) {
        select.value = promptData.mode === 'title' ? 'title' : 'concept';
        select.dataset.originalValue = select.value;
    }
    var area = document.getElementById('AI_NAMING_TITLE_PROMPT');
    if (area) {
        area.value = promptData.title_prompt || '';
        area.dataset.originalValue = area.value;
    }
    aiPromptState.defaultTitlePrompt = promptData.title_prompt_default || '';
    var maxSongs = document.getElementById('ai-prompt-max-songs');
    if (maxSongs) { maxSongs.textContent = String(promptData.max_songs); }
    var previewMax = document.getElementById('ai-prompt-preview-max');
    if (previewMax) { previewMax.textContent = String(promptData.preview_max_songs); }
    var songBlock = document.getElementById('ai-prompt-song-block');
    if (songBlock) { songBlock.textContent = promptData.example_song_block || ''; }
    aiPromptState.loaded = true;
    updateAiPromptMode();
    pollAiPromptPreview();
}

var _aiPromptModeSelect = document.getElementById('AI_NAMING_PROMPT_MODE');
if (_aiPromptModeSelect) {
    _aiPromptModeSelect.addEventListener('change', updateAiPromptMode);
}
var _aiPromptReset = document.getElementById('ai-prompt-reset');
if (_aiPromptReset) {
    _aiPromptReset.addEventListener('click', resetAiPromptToDefault);
}
var _aiPromptPreviewStart = document.getElementById('ai-prompt-preview-start');
if (_aiPromptPreviewStart) {
    _aiPromptPreviewStart.addEventListener('click', startAiPromptPreview);
}
var _aiPromptPreviewStop = document.getElementById('ai-prompt-preview-stop');
if (_aiPromptPreviewStop) {
    _aiPromptPreviewStop.addEventListener('click', stopAiPromptPreview);
}

// ---------------------------------------------------------------------------
// Lyrics API section - interactive analyze & configure
// ---------------------------------------------------------------------------
var lyricsApiState = {};
[1, 2].forEach(function(s) {
    lyricsApiState[s] = {exampleUrl: '', params: {}, paramRoles: {}, pathSegments: [], pathRoles: {}, jsonObj: null, selectedField: null};
});

function populateLyricsApiFields(lyricsApiData) {
    if (!lyricsApiData) return;
    [1, 2].forEach(function(slot) {
        var pre = 'LYRICS_API_' + slot + '_';
        var get = function(k) { return lyricsApiData[pre + k] || {}; };
        var urlTemplate = get('URL_TEMPLATE').value || '';
        var artistParam = get('ARTIST_PARAM').value || '';
        var titleParam  = get('TITLE_PARAM').value  || '';
        var lyricsField = get('LYRICS_FIELD').value || '';
        var apikeyParam = get('APIKEY_PARAM').value || '';
        var apikeyHasVal = get('APIKEY_VALUE').has_value || false;
        var timeout     = get('TIMEOUT').value || '5';
        function setHidden(name, val) {
            var el = document.getElementById(name);
            if (el) { el.value = val; el.dataset.originalValue = val; }
        }
        setHidden(pre + 'URL_TEMPLATE', urlTemplate);
        setHidden(pre + 'ARTIST_PARAM', artistParam);
        setHidden(pre + 'TITLE_PARAM',  titleParam);
        setHidden(pre + 'LYRICS_FIELD', lyricsField);
        setHidden(pre + 'APIKEY_PARAM', apikeyParam);
        var akEl = document.getElementById(pre + 'APIKEY_VALUE');
        if (akEl) { akEl.value = apikeyHasVal ? '********' : ''; akEl.dataset.originalValue = akEl.value; }
        var toEl = document.getElementById(pre + 'TIMEOUT');
        if (toEl) { toEl.value = timeout; toEl.dataset.originalValue = timeout; }
        var isPathBased = urlTemplate.indexOf('{artist}') !== -1 && urlTemplate.indexOf('{title}') !== -1;
        var configComplete = urlTemplate && lyricsField && (isPathBased || (artistParam && titleParam));
        if (configComplete) {
            showLyricsApiSlotSummary(slot, urlTemplate, artistParam, titleParam, lyricsField, apikeyParam, apikeyHasVal);
            var inputRow = document.getElementById('lyrics-api-' + slot + '-input-row');
            if (inputRow) inputRow.style.display = 'none';
            var toRow = document.getElementById('lyrics-api-' + slot + '-timeout-row');
            if (toRow) toRow.style.display = 'flex';
        }
    });
}

function showLyricsApiStatus(slot, type, msg) {
    var row = document.getElementById('lyrics-api-' + slot + '-analyze-status');
    var el  = document.getElementById('lyrics-api-' + slot + '-status-msg');
    if (!row || !el) return;
    row.style.display = 'block';
    el.className = 'inline-feedback status-' + type;
    el.textContent = msg;
}

function analyzeLyricsApiSlot(slot) {
    var urlEl = document.getElementById('lyrics-api-' + slot + '-example-url');
    var url = urlEl ? urlEl.value.trim() : '';
    if (!url) { showLyricsApiStatus(slot, 'failure', 'Please enter an example URL.'); return; }
    var btn = document.getElementById('lyrics-api-' + slot + '-analyze-btn');
    if (btn) btn.disabled = true;
    showLyricsApiStatus(slot, 'pending', 'Calling the API\u2026');
    fetch('/api/setup/lyrics-api/analyze', {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({example_url: url})
    }).then(function(r) {
        return r.json().catch(function() { return { error: 'HTTP ' + r.status }; });
    }).then(function(data) {
        if (btn) btn.disabled = false;
        if (data.error && !data.json_obj && !data.params) {
            showLyricsApiStatus(slot, 'failure', '\u2715 ' + apiErrorText(data, data.error));
            return;
        }
        showLyricsApiStatus(slot, data.error ? 'pending' : 'success',
            data.error ? ('\u26a0 HTTP error: ' + data.error) : '\u2713 API responded \u2014 select the lyrics field below.');
        var state = lyricsApiState[slot];
        state.exampleUrl    = url;
        state.params        = data.params        || {};
        state.pathSegments  = data.path_segments || [];
        state.pathRoles     = {};
        state.jsonObj       = (data.json_obj !== undefined) ? data.json_obj : null;
        state.selectedField = (data.guesses && data.guesses.lyrics_field) || null;
        state.paramRoles    = {};
        var g = data.guesses || {};
        Object.keys(state.params).forEach(function(pname) {
            if      (pname === g.artist_param) state.paramRoles[pname] = 'artist';
            else if (pname === g.title_param)  state.paramRoles[pname] = 'title';
            else if (pname === g.apikey_param) state.paramRoles[pname] = 'apikey';
            else                               state.paramRoles[pname] = 'none';
        });
        // Apply server-side path-segment role guesses (e.g. last two segments => artist/title)
        if (g.path_roles && typeof g.path_roles === 'object') {
            Object.keys(g.path_roles).forEach(function(idx) {
                state.pathRoles[idx] = g.path_roles[idx];
            });
        }
        // Auto-suggest timeout: actual response time + 20%, minimum 2 extra seconds
        if (data.elapsed_ms != null) {
            var elapsed = data.elapsed_ms / 1000;
            var suggested = Math.max(elapsed * 1.2, elapsed + 2);
            suggested = Math.round(suggested * 2) / 2; // round to nearest 0.5s
            state.suggestedTimeout = Math.max(suggested, 2);
        } else {
            state.suggestedTimeout = 5;
        }
        renderLyricsApiAnalysis(slot);
    }).catch(function(err) {
        if (btn) btn.disabled = false;
        showLyricsApiStatus(slot, 'failure', '\u2715 ' + (err.message || err));
    });
}

function renderLyricsApiAnalysis(slot) {
    var area = document.getElementById('lyrics-api-' + slot + '-analyze-area');
    if (!area) return;
    area.innerHTML = '';
    area.style.display = 'block';
    var state = lyricsApiState[slot];
    var paramNames = Object.keys(state.params);
    if (paramNames.length > 0) {
        var sec = document.createElement('div');
        sec.style.marginBottom = '1.25rem';
        var hdr = document.createElement('p');
        hdr.style.cssText = 'font-weight:600; margin-bottom:0.5rem;';
        hdr.textContent = 'URL parameters \u2014 assign the role of each:';
        sec.appendChild(hdr);
        var grid = document.createElement('div');
        grid.style.cssText = 'display:grid; grid-template-columns:auto 1fr auto; gap:0.4rem 0.9rem; align-items:center;';
        paramNames.forEach(function(pname) {
            var nameEl = document.createElement('code');
            nameEl.textContent = pname;
            nameEl.style.cssText = 'background:var(--bg-card,#f0f0f0); padding:0.15rem 0.45rem; border-radius:4px; white-space:nowrap;';
            var val = String(state.params[pname] || '');
            var valEl = document.createElement('span');
            valEl.textContent = val.length > 45 ? val.substring(0, 45) + '\u2026' : val;
            valEl.style.cssText = 'color:var(--text-muted,#666); font-size:0.9rem; min-width:0; overflow:hidden;';
            var sel = document.createElement('select');
            sel.name = 'lyrics_param_role';
            sel.style.cssText = 'width:auto; margin-bottom:0; padding:0.35rem 0.55rem; font-size:0.88rem;';
            [['none','\u2014 ignore \u2014'],['artist','Artist'],['title','Title'],['apikey','API key']].forEach(function(r) {
                var opt = document.createElement('option');
                opt.value = r[0]; opt.textContent = r[1]; sel.appendChild(opt);
            });
            sel.value = state.paramRoles[pname] || 'none';
            (function(pn) {
                sel.addEventListener('change', function() {
                    state.paramRoles[pn] = sel.value;
                    updateLyricsApiHiddenInputs(slot);
                });
            })(pname);
            grid.appendChild(nameEl);
            grid.appendChild(valEl);
            grid.appendChild(sel);
        });
        sec.appendChild(grid);
        area.appendChild(sec);
    }
    var pathSegs = state.pathSegments || [];
    if (pathSegs.length > 0) {
        var pathSec = document.createElement('div');
        pathSec.style.marginBottom = '1.25rem';
        var pathHdr = document.createElement('p');
        pathHdr.style.cssText = 'font-weight:600; margin-bottom:0.5rem;';
        pathHdr.textContent = 'URL path values \u2014 assign the role of each:';
        pathSec.appendChild(pathHdr);
        var pathGrid = document.createElement('div');
        pathGrid.style.cssText = 'display:grid; grid-template-columns:auto 1fr auto; gap:0.4rem 0.9rem; align-items:center;';
        pathSegs.forEach(function(seg) {
            var nameEl = document.createElement('code');
            nameEl.textContent = '/' + seg.value;
            nameEl.style.cssText = 'background:var(--bg-card,#f0f0f0); padding:0.15rem 0.45rem; border-radius:4px; white-space:nowrap;';
            var emptyEl = document.createElement('span');
            var sel = document.createElement('select');
            sel.name = 'lyrics_path_role';
            sel.style.cssText = 'width:auto; margin-bottom:0; padding:0.35rem 0.55rem; font-size:0.88rem;';
            [['none','\u2014 ignore \u2014'],['artist','Artist'],['title','Title']].forEach(function(r) {
                var opt = document.createElement('option');
                opt.value = r[0]; opt.textContent = r[1]; sel.appendChild(opt);
            });
            sel.value = (state.pathRoles || {})[seg.index] || 'none';
            (function(idx) {
                sel.addEventListener('change', function() {
                    state.pathRoles[idx] = sel.value;
                    updateLyricsApiHiddenInputs(slot);
                });
            })(seg.index);
            pathGrid.appendChild(nameEl);
            pathGrid.appendChild(emptyEl);
            pathGrid.appendChild(sel);
        });
        pathSec.appendChild(pathGrid);
        area.appendChild(pathSec);
    }
    if (state.jsonObj !== null && typeof state.jsonObj === 'object') {
        var treeHdr = document.createElement('p');
        treeHdr.style.cssText = 'font-weight:600; margin-bottom:0.5rem;';
        treeHdr.textContent = 'API response \u2014 click Select next to the field that contains the lyrics:';
        area.appendChild(treeHdr);
        var treeWrap = document.createElement('div');
        treeWrap.id = 'lyrics-api-' + slot + '-tree';
        treeWrap.style.cssText = 'font-family:monospace; font-size:0.87rem; background:var(--bg-card,#f8f9fb); border:1px solid var(--border-color,#ccc); border-radius:8px; padding:1rem; max-height:360px; overflow-y:auto;';
        treeWrap.appendChild(buildJsonTreeEl(state.jsonObj, '', slot, 0));
        area.appendChild(treeWrap);
    } else if (state.jsonObj === null) {
        var noJson = document.createElement('p');
        noJson.style.cssText = 'color:var(--text-muted,#666); font-size:0.9rem; margin-top:0.5rem;';
        noJson.textContent = 'The API did not return valid JSON. Check the URL and try again.';
        area.appendChild(noJson);
    }
    var selRow = document.createElement('div');
    selRow.id = 'lyrics-api-' + slot + '-selected-display';
    selRow.style.cssText = 'margin-top:0.75rem; font-weight:500; font-size:0.95rem;';
    if (state.selectedField) {
        selRow.textContent = 'Lyrics field: ' + state.selectedField;
        selRow.style.color = 'var(--status-success-text,#1f4f1f)';
    } else {
        selRow.textContent = 'No lyrics field selected yet \u2014 click Select on a field above.';
        selRow.style.color = 'var(--text-muted,#666)';
    }
    area.appendChild(selRow);
    updateLyricsApiHiddenInputs(slot);
    highlightSelectedField(slot);
    // Show timeout field and apply suggested value
    var toRow = document.getElementById('lyrics-api-' + slot + '-timeout-row');
    if (toRow) toRow.style.display = 'flex';
    var toInput = document.getElementById('LYRICS_API_' + slot + '_TIMEOUT');
    if (toInput && state.suggestedTimeout) {
        toInput.value = state.suggestedTimeout;
        try { delete toInput.dataset.originalValue; } catch (_) { toInput.dataset.originalValue = undefined; }
    }
}

function buildJsonTreeEl(obj, path, slot, depth) {
    var el = document.createElement('div');
    el.style.marginLeft = depth > 0 ? '1.2rem' : '0';
    if (typeof obj !== 'object' || obj === null) { el.textContent = String(obj); return el; }
    if (Array.isArray(obj)) {
        var note = document.createElement('span');
        note.style.color = '#888';
        note.textContent = '[' + obj.length + ' items]';
        el.appendChild(note);
        obj.slice(0, 3).forEach(function(item, i) {
            el.appendChild(buildJsonTreeEl(item, path + '[' + i + ']', slot, depth + 1));
        });
        return el;
    }
    Object.keys(obj).forEach(function(k) {
        var childPath = path ? path + '.' + k : k;
        var v = obj[k];
        var row = document.createElement('div');
        row.style.cssText = 'display:flex; align-items:flex-start; gap:0.4rem; margin-bottom:0.2rem; flex-wrap:wrap;';
        var keyEl = document.createElement('span');
        keyEl.style.cssText = 'color:var(--accent-color,#3675f1); font-weight:600; white-space:nowrap;';
        keyEl.textContent = k + ': ';
        row.appendChild(keyEl);
        if (typeof v === 'object' && v !== null) {
            var nested = document.createElement('div');
            nested.style.flex = '1 1 100%';
            nested.appendChild(buildJsonTreeEl(v, childPath, slot, depth + 1));
            row.appendChild(nested);
        } else {
            var strVal = v === null ? 'null' : String(v);
            var isText = typeof v === 'string' && v.length > 0;
            var isLong = isText && (v.length > 30 || v.indexOf('\n') !== -1);
            var valEl = document.createElement('span');
            valEl.textContent = strVal.length > 80 ? strVal.substring(0, 80) + '\u2026' : strVal;
            valEl.style.cssText = 'flex:1; min-width:0; word-break:break-word; color:' + (typeof v === 'string' ? 'var(--text-main,#111)' : '#888') + ';';
            row.appendChild(valEl);
            if (isText) {
                var btn = document.createElement('button');
                btn.type = 'button';
                btn.textContent = 'Select';
                btn.dataset.fieldPath = childPath;
                btn.style.cssText = 'font-size:0.78rem; padding:0.15rem 0.55rem; white-space:nowrap; border-radius:5px; border:none; cursor:pointer; flex-shrink:0;' +
                    (isLong ? 'background:var(--accent-color,#3675f1); color:#fff;' : 'background:var(--bg-card,#e0e0e0); color:var(--text-main,#333);');
                (function(cp, s) {
                    btn.addEventListener('click', function() { selectLyricsField(s, cp); });
                })(childPath, slot);
                row.appendChild(btn);
            }
        }
        el.appendChild(row);
    });
    return el;
}

function selectLyricsField(slot, path) {
    lyricsApiState[slot].selectedField = path;
    var disp = document.getElementById('lyrics-api-' + slot + '-selected-display');
    if (disp) { disp.textContent = 'Lyrics field: ' + path; disp.style.color = 'var(--status-success-text,#1f4f1f)'; }
    highlightSelectedField(slot);
    updateLyricsApiHiddenInputs(slot);
}

function highlightSelectedField(slot) {
    var tree = document.getElementById('lyrics-api-' + slot + '-tree');
    if (!tree) return;
    var selectedPath = lyricsApiState[slot].selectedField;
    tree.querySelectorAll('button[data-field-path]').forEach(function(btn) {
        if (btn.dataset.fieldPath === selectedPath) {
            btn.textContent = '\u2713 Selected';
            btn.style.background = 'var(--status-success-bg,#e6f4ea)';
            btn.style.color = 'var(--status-success-text,#1f4f1f)';
        } else if (btn.textContent === '\u2713 Selected') {
            btn.textContent = 'Select';
            btn.style.background = 'var(--bg-card,#e0e0e0)';
            btn.style.color = 'var(--text-main,#333)';
        }
    });
}

function buildUrlTemplate(exampleUrl, paramRoles, params, pathSegments, pathRoles) {
    try {
        var parsed = new URL(exampleUrl);
        var artistParam = null, titleParam = null, apikeyParam = null, apikeyValue = null;
        Object.keys(paramRoles).forEach(function(pname) {
            var role = paramRoles[pname];
            if      (role === 'artist') artistParam = pname;
            else if (role === 'title')  titleParam  = pname;
            else if (role === 'apikey') { apikeyParam = pname; apikeyValue = String(params[pname] || ''); }
        });
        var artistInPath = false, titleInPath = false;
        (pathSegments || []).forEach(function(seg) {
            var role = (pathRoles || {})[seg.index] || 'none';
            if (role === 'artist') artistInPath = true;
            if (role === 'title')  titleInPath  = true;
        });
        if ((!artistParam && !artistInPath) || (!titleParam && !titleInPath)) return null;
        // Substitute dynamic path segments
        var pathParts = parsed.pathname.split('/');
        var segIdx = 0;
        var allSegs = pathSegments || [];
        for (var i = 0; i < pathParts.length; i++) {
            if (!pathParts[i]) { continue; }
            var thisSeg = null;
            for (var j = 0; j < allSegs.length; j++) {
                if (allSegs[j].index === segIdx) { thisSeg = allSegs[j]; break; }
            }
            if (thisSeg) {
                var segRole = (pathRoles || {})[thisSeg.index] || 'none';
                if      (segRole === 'artist') pathParts[i] = '{artist}';
                else if (segRole === 'title')  pathParts[i] = '{title}';
            }
            segIdx++;
        }
        var newPath = pathParts.join('/');
        var newParams = new URLSearchParams();
        (new URLSearchParams(parsed.search)).forEach(function(val, key) {
            var role = paramRoles[key] || 'none';
            if      (role === 'artist') newParams.set(key, '{artist}');
            else if (role === 'title')  newParams.set(key, '{title}');
            else if (role === 'apikey') { /* omit from template */ }
            else                        newParams.set(key, val);
        });
        var qs = newParams.toString()
            .replace(/%7Bartist%7D/gi, '{artist}')
            .replace(/%7Btitle%7D/gi,  '{title}');
        var template = parsed.origin + newPath + (qs ? '?' + qs : '');
        return {template: template, artistParam: artistParam, titleParam: titleParam, apikeyParam: apikeyParam, apikeyValue: apikeyValue};
    } catch(e) { return null; }
}

function updateLyricsApiHiddenInputs(slot) {
    var state = lyricsApiState[slot];
    var result = buildUrlTemplate(state.exampleUrl, state.paramRoles, state.params, state.pathSegments, state.pathRoles);
    var pre = 'LYRICS_API_' + slot + '_';
    function setVal(id, val) {
        var el = document.getElementById(id);
        if (!el) return;
        el.value = val;
        // Mark as user-modified so collectConfigFromForm() always includes
        // it in the diff, even if the new value happens to match what was
        // previously saved.
        try { delete el.dataset.originalValue; } catch (_) { el.dataset.originalValue = undefined; }
    }
    if (result) {
        setVal(pre + 'URL_TEMPLATE', result.template);
        setVal(pre + 'ARTIST_PARAM', result.artistParam || '');
        setVal(pre + 'TITLE_PARAM',  result.titleParam  || '');
        setVal(pre + 'APIKEY_PARAM', result.apikeyParam || '');
        if (result.apikeyValue !== null) setVal(pre + 'APIKEY_VALUE', result.apikeyValue);
    }
    if (state.selectedField !== null) setVal(pre + 'LYRICS_FIELD', state.selectedField);
    if (result && state.selectedField) {
        showLyricsApiSlotSummary(slot, result.template, result.artistParam, result.titleParam,
            state.selectedField, result.apikeyParam, !!(result.apikeyValue));
    }
}

function showLyricsApiSlotSummary(slot, template, artistParam, titleParam, lyricsField, apikeyParam, apikeyHasVal) {
    var summary = document.getElementById('lyrics-api-' + slot + '-config-summary');
    if (!summary) return;
    summary.style.display = 'block';
    summary.innerHTML = '';
    // Header row: title + delete button
    var headerRow = document.createElement('div');
    headerRow.style.cssText = 'display:flex; align-items:center; justify-content:space-between; margin-bottom:0.6rem;';
    var title = document.createElement('p');
    title.style.cssText = 'font-weight:700; margin:0; color:var(--status-success-text,#1f4f1f);';
    title.textContent = '\u2713 Slot ' + slot + ' configured \u2014 will be saved with the form';
    var deleteBtn = document.createElement('button');
    deleteBtn.type = 'button';
    deleteBtn.textContent = '\u2715 Delete';
    deleteBtn.style.cssText = 'background:var(--status-failure-bg,#fdecea); color:var(--status-failure-text,#7a1f1f); border:1px solid var(--status-failure-border,#f5c2c0); font-weight:600; font-size:0.85rem; padding:0.3rem 0.7rem; border-radius:6px; cursor:pointer; white-space:nowrap;';
    (function(s, tpl, ap, tp, lf, akp, akv) {
        deleteBtn.addEventListener('click', function() { pendingDeleteLyricsApiSlot(s, tpl, ap, tp, lf, akp, akv); });
    })(slot, template, artistParam, titleParam, lyricsField, apikeyParam, apikeyHasVal);
    headerRow.appendChild(title);
    headerRow.appendChild(deleteBtn);
    summary.appendChild(headerRow);
    var info = [['URL template', template]];
    if (artistParam) info.push(['Artist param', artistParam]);
    if (titleParam)  info.push(['Title param',  titleParam]);
    info.push(['Lyrics field', lyricsField]);
    if (apikeyParam) info.push(['API key param', apikeyParam]);
    if (apikeyHasVal) info.push(['API key', '(set)']);
    var dl = document.createElement('dl');
    dl.style.cssText = 'margin:0; display:grid; grid-template-columns:auto 1fr; gap:0.2rem 1rem; font-size:0.92rem;';
    info.forEach(function(pair) {
        var dt = document.createElement('dt'); dt.style.fontWeight = '600'; dt.textContent = pair[0];
        var dd = document.createElement('dd'); dd.style.cssText = 'margin:0; word-break:break-all;'; dd.textContent = pair[1];
        dl.appendChild(dt); dl.appendChild(dd);
    });
    summary.appendChild(dl);
    var editBtn = document.createElement('button');
    editBtn.type = 'button';
    editBtn.textContent = 'Re-analyze';
    editBtn.style.cssText = 'margin-top:0.75rem; background:var(--bg-input,#fff); color:var(--text-main,#333); border:1px solid var(--border-color,#ccc); font-weight:400;';
    (function(s) {
        editBtn.addEventListener('click', function() {
            var inputRow = document.getElementById('lyrics-api-' + s + '-input-row');
            if (inputRow) inputRow.style.display = 'flex';
            var analyzeArea = document.getElementById('lyrics-api-' + s + '-analyze-area');
            if (analyzeArea && lyricsApiState[s].jsonObj) analyzeArea.style.display = 'block';
        });
    })(slot);
    summary.appendChild(editBtn);
}

// Show a "pending deletion" warning - hidden inputs are cleared so the next Save
// will commit the deletion, but the user can Undo before that.
function pendingDeleteLyricsApiSlot(slot, template, artistParam, titleParam, lyricsField, apikeyParam, apikeyHasVal) {
    var pre = 'LYRICS_API_' + slot + '_';
    // Snapshot current values for Undo
    var snapshot = {};
    ['URL_TEMPLATE','ARTIST_PARAM','TITLE_PARAM','LYRICS_FIELD','APIKEY_PARAM','APIKEY_VALUE','TIMEOUT'].forEach(function(k) {
        var el = document.getElementById(pre + k);
        snapshot[k] = el ? el.value : '';
    });
    // Clear hidden inputs so Save will delete this slot
    ['URL_TEMPLATE','ARTIST_PARAM','TITLE_PARAM','LYRICS_FIELD','APIKEY_PARAM','APIKEY_VALUE'].forEach(function(k) {
        var el = document.getElementById(pre + k);
        if (el) el.value = '';
    });
    var toInput = document.getElementById(pre + 'TIMEOUT');
    if (toInput) toInput.value = '5';
    // Replace summary with a warning banner
    var summary = document.getElementById('lyrics-api-' + slot + '-config-summary');
    if (!summary) return;
    summary.style.display = 'block';
    summary.style.background = 'var(--status-warning-bg,#fff8e1)';
    summary.style.borderColor = 'var(--status-warning-border,#ffe082)';
    summary.innerHTML = '';
    var row = document.createElement('div');
    row.style.cssText = 'display:flex; align-items:center; justify-content:space-between; flex-wrap:wrap; gap:0.5rem;';
    var msg = document.createElement('span');
    msg.style.cssText = 'font-weight:600; color:var(--status-warning-text,#7a5c00);';
    msg.textContent = '\u26a0\ufe0f Slot ' + slot + ' will be deleted when you save the form.';
    var undoBtn = document.createElement('button');
    undoBtn.type = 'button';
    undoBtn.textContent = 'Undo';
    undoBtn.style.cssText = 'font-weight:600; font-size:0.85rem; padding:0.3rem 0.8rem; border-radius:6px; cursor:pointer;';
    (function(s, snap, tpl, ap, tp, lf, akp, akv) {
        undoBtn.addEventListener('click', function() {
            // Restore hidden inputs
            ['URL_TEMPLATE','ARTIST_PARAM','TITLE_PARAM','LYRICS_FIELD','APIKEY_PARAM','APIKEY_VALUE','TIMEOUT'].forEach(function(k) {
                var el = document.getElementById('LYRICS_API_' + s + '_' + k);
                if (el) el.value = snap[k] || '';
            });
            // Restore summary card
            summary.style.background = '';
            summary.style.borderColor = '';
            showLyricsApiSlotSummary(s, tpl, ap, tp, lf, akp, akv);
        });
    })(slot, snapshot, template, artistParam, titleParam, lyricsField, apikeyParam, apikeyHasVal);
    row.appendChild(msg);
    row.appendChild(undoBtn);
    summary.appendChild(row);
}

function clearLyricsApiSlot(slot) {
    var state = lyricsApiState[slot];
    state.exampleUrl = ''; state.params = {}; state.paramRoles = {};
    state.pathSegments = []; state.pathRoles = {};
    state.jsonObj = null; state.selectedField = null; state.suggestedTimeout = null;
    var pre = 'LYRICS_API_' + slot + '_';
    ['URL_TEMPLATE','ARTIST_PARAM','TITLE_PARAM','LYRICS_FIELD','APIKEY_PARAM','APIKEY_VALUE'].forEach(function(k) {
        var el = document.getElementById(pre + k);
        if (el) { el.value = ''; el.dataset.originalValue = ''; }
    });
    var toInput = document.getElementById(pre + 'TIMEOUT');
    if (toInput) { toInput.value = '5'; toInput.dataset.originalValue = '5'; }
    var summary = document.getElementById('lyrics-api-' + slot + '-config-summary');
    if (summary) { summary.style.display = 'none'; summary.innerHTML = ''; summary.style.background = ''; summary.style.borderColor = ''; }
    var analyzeArea = document.getElementById('lyrics-api-' + slot + '-analyze-area');
    if (analyzeArea) { analyzeArea.style.display = 'none'; analyzeArea.innerHTML = ''; }
    var statusRow = document.getElementById('lyrics-api-' + slot + '-analyze-status');
    if (statusRow) statusRow.style.display = 'none';
    var toRow = document.getElementById('lyrics-api-' + slot + '-timeout-row');
    if (toRow) toRow.style.display = 'none';
    var inputRow = document.getElementById('lyrics-api-' + slot + '-input-row');
    if (inputRow) { inputRow.style.display = 'flex'; }
    var urlInput = document.getElementById('lyrics-api-' + slot + '-example-url');
    if (urlInput) urlInput.value = '';
}

var _lyricsBtn1 = document.getElementById('lyrics-api-1-analyze-btn');
if (_lyricsBtn1) { _lyricsBtn1.addEventListener('click', function() { analyzeLyricsApiSlot(1); }); }
var _lyricsBtn2 = document.getElementById('lyrics-api-2-analyze-btn');
if (_lyricsBtn2) { _lyricsBtn2.addEventListener('click', function() { analyzeLyricsApiSlot(2); }); }

loadSetupData();

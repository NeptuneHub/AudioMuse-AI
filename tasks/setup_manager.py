# AudioMuse-AI - https://github.com/NeptuneHub/AudioMuse-AI
# Copyright (C) 2025 NeptuneHub
# SPDX-License-Identifier: AGPL-3.0-only
#
# This program is free software: you can redistribute it and/or modify it under
# the terms of the GNU Affero General Public License v3.0. See the LICENSE file
# in the project root or <https://github.com/NeptuneHub/AudioMuse-AI/blob/main/LICENSE>

"""Persist first-run setup and runtime config overrides in the database.

Backs the setup wizard by storing config values in the app_config table so they
survive restarts and take precedence over environment defaults from config.py.

Main Features:
* ``hydrate_worker_config`` re-projects the database settings onto the config
  globals in a worker process (a worker often boots before Postgres is
  reachable and would otherwise run on env-only values); a boot whose
  import-time pass already projected the default music server row skips the
  reload in two flag reads, and the no-default-server warning fires once per
  process, not once per job.
* Reads and writes typed config overrides (casting stored strings back to the
  default's type) and, at every web start, writes each persistable parameter
  that has no row yet with the value the process runs with (environment or
  config.py default), never rewriting an existing row, so from then on the
  database is the only source of that value.
* Removes database overrides that no longer correspond to persistable
  parameters in config.py, without rewriting values that are still valid.
* Hashes secrets with Argon2, skips re-hashing values already hashed, treats
  placeholder values as unset, and reports whether server/auth setup is complete.
* The connection is always ``config.DATABASE_URL`` and is resolved on first use,
  not at construction, so importing this module never pulls in config. In a
  frozen build only a supervised child connects at all: the standalone launcher
  imports config before its embedded Postgres exists and must dial nothing, and
  ``build_child_env`` sets SERVICE_TYPE on exactly the children.
"""

import os
import datetime
import json
import logging
import psycopg2
from argon2 import PasswordHasher
from argon2 import exceptions as argon2_exceptions
from psycopg2.extras import RealDictCursor

DEFAULT_CONFIG_TABLE = "app_config"

_WARNED_NO_DEFAULT_SERVER = False


def hydrate_worker_config():
    global _WARNED_NO_DEFAULT_SERVER
    import config

    if config.DB_OVERRIDES_LOADED and config.DB_DEFAULT_SERVER_PROJECTED:
        return True
    logger = logging.getLogger(__name__)
    try:
        config.refresh_config()
    except Exception:
        logger.exception("Could not reload the config from the database at worker start")
        return False
    if not config.DB_DEFAULT_SERVER_PROJECTED:
        if not _WARNED_NO_DEFAULT_SERVER:
            _WARNED_NO_DEFAULT_SERVER = True
            logger.warning(
                "This worker has no default music server after reloading from the "
                "database. Any job that does not carry a server id will fall back to "
                "the env-only settings until the setup wizard is completed."
            )
        return False
    return True


class SetupManager:
    def __init__(self, database_url=None):
        self._database_url = database_url or None
        self._database_url_resolved = self._database_url is not None
        self.logger = logging.getLogger(__name__)
        self._password_hasher = PasswordHasher()

    @property
    def database_url(self):
        if not self._database_url_resolved:
            self._database_url = self._get_database_url()
            self._database_url_resolved = True
        return self._database_url

    @database_url.setter
    def database_url(self, value):
        self._database_url = value
        self._database_url_resolved = True

    def _get_database_url(self):
        import sys

        if getattr(sys, "frozen", False) and not os.environ.get("SERVICE_TYPE"):
            return None

        import config

        return config.DATABASE_URL

    def get_connection(self):
        if not self.database_url:
            raise RuntimeError("DATABASE_URL is not configured")
        return psycopg2.connect(self.database_url, connect_timeout=30)

    def ensure_table(self):
        if self.database_url is None:
            return
        try:
            with self.get_connection() as conn:
                with conn.cursor() as cur:
                    cur.execute("SELECT pg_advisory_lock(726354821)")
                    try:
                        cur.execute(
                            "SELECT EXISTS (SELECT 1 FROM information_schema.tables WHERE table_name = %s)",
                            (DEFAULT_CONFIG_TABLE,),
                        )
                        if not cur.fetchone()[0]:
                            cur.execute(f"""
                                CREATE TABLE {DEFAULT_CONFIG_TABLE} (
                                    key TEXT PRIMARY KEY,
                                    value TEXT NOT NULL,
                                    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                                )
                            """)
                    finally:
                        cur.execute("SELECT pg_advisory_unlock(726354821)")
                conn.commit()
        except Exception:
            self.logger.warning("Could not ensure setup config table", exc_info=True)

    def config_table_exists(self):
        try:
            with self.get_connection() as conn:
                with conn.cursor() as cur:
                    cur.execute(
                        "SELECT EXISTS (SELECT 1 FROM information_schema.tables WHERE table_name = %s)",
                        (DEFAULT_CONFIG_TABLE,),
                    )
                    return bool(cur.fetchone()[0])
        except Exception:
            self.logger.warning("Unable to determine app_config table existence", exc_info=True)
            return False

    def get_raw_overrides(self, ensure_table=True):
        if self.database_url is None:
            return {}
        try:
            if ensure_table:
                self.ensure_table()
            elif not self.config_table_exists():
                return {}
            with self.get_connection() as conn:
                with conn.cursor(cursor_factory=RealDictCursor) as cur:
                    cur.execute(f"SELECT key, value FROM {DEFAULT_CONFIG_TABLE}")
                    return {row["key"]: row["value"] for row in cur.fetchall()}
        except Exception:
            self.logger.warning("Unable to read setup config overrides from DB", exc_info=True)
            return {}

    def get_default_music_server(self):
        """The music_servers default row, the single source of truth for the
        media-server settings config projects onto its globals. None when the
        table does not exist yet (pre-migration boot) or on any read problem,
        so importing config can never fail because of the registry."""
        if self.database_url is None:
            return None
        try:
            with self.get_connection() as conn:
                with conn.cursor() as cur:
                    cur.execute("SELECT to_regclass('public.music_servers') IS NOT NULL")
                    if not cur.fetchone()[0]:
                        return None
                    cur.execute(
                        "SELECT server_type, creds, music_libraries FROM music_servers "
                        "WHERE is_default LIMIT 1"
                    )
                    row = cur.fetchone()
            if not row:
                return None
            creds = row[1]
            if isinstance(creds, str):
                try:
                    creds = json.loads(creds)
                except ValueError:
                    creds = {}
            return {
                'server_type': row[0],
                'creds': creds or {},
                'music_libraries': row[2] or '',
            }
        except Exception:
            self.logger.warning("Unable to read default music server from registry", exc_info=True)
            return None

    def _looks_like_placeholder(self, value):
        if not isinstance(value, str):
            return False
        normalized = value.strip().lower()
        if not normalized:
            return True
        placeholders = [
            'your_',
            'your default',
            'your-default',
            'no-key-needed',
            'your-gemini-api-key-here',
            'your_jellyfin_url',
            'your_navidrome_url',
            'your_lyrion_url',
            'your_navidrome_user',
            'your_navidrome_password',
            'your_default_user_id',
            'your_default_token',
            'http://your_jellyfin_server',
            'http://your-navidrome-server',
            'http://your-lyrion-server',
        ]
        for placeholder in placeholders:
            if placeholder in normalized:
                return True
        return False

    def _get_env_config_values(self, config_module):
        values = {}
        excluded_keys = set(
            getattr(config_module, 'SETUP_BOOTSTRAP_EXCLUDED_KEYS', set())
        )
        excluded_keys.update(
            getattr(config_module, 'MEDIASERVER_CONFIG_KEYS', set())
        )
        excluded_keys.update(
            {
                'APP_CONFIG_RUNTIME_KEYS',
                'SETUP_BOOTSTRAP_EXCLUDED_KEYS',
                'MEDIASERVER_CONFIG_KEYS',
            }
        )
        for name, default_value in sorted(vars(config_module).items()):
            if not name.isupper() or name.startswith('_'):
                continue
            if name in excluded_keys or not self.is_persistable_value(default_value):
                continue
            values[name] = default_value
        return values

    def _is_valid_string(self, value):
        if not isinstance(value, str):
            return False
        stripped = value.strip()
        if not stripped:
            return False
        return not self._looks_like_placeholder(value)

    @property
    def server_required_fields(self):
        import config

        return config.MEDIASERVER_FIELDS_BY_TYPE

    def _is_valid_navidrome_config(self, config_module):
        if not self._is_valid_string(getattr(config_module, 'NAVIDROME_URL', '')):
            return False
        if self._is_valid_string(getattr(config_module, 'NAVIDROME_API_KEY', '')):
            return True
        return self._is_valid_string(
            getattr(config_module, 'NAVIDROME_USER', '')
        ) and self._is_valid_string(getattr(config_module, 'NAVIDROME_PASSWORD', ''))

    def _is_valid_server_config(self, config_module):
        media_type = getattr(config_module, 'MEDIASERVER_TYPE', '').strip().lower()
        if media_type not in self.server_required_fields:
            return False
        if media_type == 'navidrome':
            return self._is_valid_navidrome_config(config_module)
        return all(
            self._is_valid_string(getattr(config_module, field, ''))
            for field in self.server_required_fields[media_type]
        )

    def _is_valid_auth_config(self, config_module):
        enabled = getattr(config_module, 'AUTH_ENABLED', True)
        if isinstance(enabled, str):
            enabled = enabled.strip().lower() == 'true'
        if not enabled:
            return True

        return all(
            self._is_valid_string(getattr(config_module, field, ''))
            for field in ['AUDIOMUSE_USER', 'AUDIOMUSE_PASSWORD']
        )

    def is_valid_env_config(self, config_module):
        return self._is_valid_server_config(config_module) and self._is_valid_auth_config(
            config_module
        )

    def persist_missing_config_values(self, config_module):
        values = self._get_env_config_values(config_module)
        if not values:
            return {}
        self.ensure_table()
        try:
            with self.get_connection() as conn:
                with conn.cursor() as cur:
                    cur.execute(f"SELECT key FROM {DEFAULT_CONFIG_TABLE}")
                    saved = {row[0] for row in cur.fetchall()}
                    missing = {
                        key: values[key] for key in sorted(values)
                        if key not in saved and values[key] is not None
                    }
                    oidc_keys = list(getattr(config_module, '_OIDC_PROVIDER_DEFAULTS', {}))
                    oidc_flag_seeded = False
                    if oidc_keys and 'OIDC_ENABLED' in values:
                        if 'OIDC_ENABLED' in missing:
                            cur.execute(
                                f"INSERT INTO {DEFAULT_CONFIG_TABLE} (key, value) VALUES (%s, %s) "  # nosec B608 - table name is a module constant; values are bound params
                                "ON CONFLICT (key) DO NOTHING",
                                ('OIDC_ENABLED', self.format_value(missing['OIDC_ENABLED'])),
                            )
                            oidc_flag_seeded = True
                        cur.execute(
                            f"SELECT value FROM {DEFAULT_CONFIG_TABLE} WHERE key = %s FOR UPDATE",  # nosec B608 - table name is a module constant; values are bound params
                            ('OIDC_ENABLED',),
                        )
                        row = cur.fetchone()
                        disabled = row is not None and not self.cast_value(False, row[0])
                        if 'AUTH_ENABLED' in values:
                            cur.execute(
                                f"SELECT value FROM {DEFAULT_CONFIG_TABLE} WHERE key = %s FOR UPDATE",  # nosec B608 - table name is a module constant; values are bound params
                                ('AUTH_ENABLED',),
                            )
                            auth_row = cur.fetchone()
                            auth_enabled = (self.cast_config_value('AUTH_ENABLED', True, auth_row[0])
                                            if auth_row else config_module.AUTH_ENABLED)
                            if not auth_enabled and not disabled:
                                cur.execute(
                                    f"UPDATE {DEFAULT_CONFIG_TABLE} SET value = %s WHERE key = %s",  # nosec B608 - table name is a module constant; values are bound params
                                    ('False', 'OIDC_ENABLED'),
                                )
                                disabled = True
                        if disabled:
                            cur.execute(f"DELETE FROM {DEFAULT_CONFIG_TABLE} WHERE key = ANY(%s)", (oidc_keys,))  # nosec B608 - table name is a module constant; values are bound params
                        if disabled or not config_module.OIDC_ENABLED:
                            missing = {key: value for key, value in missing.items() if key not in oidc_keys}
                    for key, value in missing.items():
                        if key == 'OIDC_ENABLED' and oidc_flag_seeded:
                            continue
                        cur.execute(
                            f"INSERT INTO {DEFAULT_CONFIG_TABLE} (key, value) VALUES (%s, %s) "
                            "ON CONFLICT (key) DO NOTHING",
                            (key, self.format_value(value)),
                        )
                conn.commit()
        except Exception:
            self.logger.warning("Unable to persist the config parameters missing from app_config", exc_info=True)
            raise
        if missing:
            self.logger.info(
                "Saved %d config parameters that had no app_config row yet: %s",
                len(missing), ", ".join(missing),
            )
        return missing

    def neural_fingerprints_exist(self):
        if self.database_url is None:
            return False
        try:
            with self.get_connection() as conn:
                with conn.cursor() as cur:
                    cur.execute(
                        "SELECT EXISTS (SELECT 1 FROM information_schema.columns "
                        "WHERE table_name = 'embedding' AND column_name = 'neural_fingerprint')"
                    )
                    if cur.fetchone()[0] is not True:
                        return False
                    cur.execute("SELECT EXISTS (SELECT 1 FROM embedding WHERE neural_fingerprint IS NOT NULL)")
                    return cur.fetchone()[0] is True
        except Exception:
            self.logger.warning("Unable to check the library for neural fingerprints", exc_info=True)
            return False

    def prune_obsolete_config_values(self, config_module):
        config_values = self._get_env_config_values(config_module)
        if not config_values:
            raise RuntimeError(
                "Refusing to prune app_config because config.py exposes no "
                "persistable parameters"
            )
        valid_keys = sorted(
            set(config_values)
            | set(getattr(config_module, 'APP_CONFIG_RUNTIME_KEYS', set()))
            | {'AUDIOMUSE_USER', 'AUDIOMUSE_PASSWORD'}
        )
        runtime_prefixes = [
            prefix + '%'
            for prefix in getattr(config_module, 'APP_CONFIG_RUNTIME_KEY_PREFIXES', ())
        ]

        self.ensure_table()
        try:
            with self.get_connection() as conn:
                with conn.cursor() as cur:
                    if runtime_prefixes:
                        cur.execute(
                            f"DELETE FROM {DEFAULT_CONFIG_TABLE} "  # nosec B608 - table name is a module constant; values are bound params
                            "WHERE NOT (key = ANY(%s)) AND NOT (key LIKE ANY(%s)) RETURNING key",
                            (valid_keys, runtime_prefixes),
                        )
                    else:
                        cur.execute(
                            f"DELETE FROM {DEFAULT_CONFIG_TABLE} "  # nosec B608 - table name is a module constant; values are bound params
                            "WHERE NOT (key = ANY(%s)) RETURNING key",
                            (valid_keys,),
                        )
                    removed_keys = sorted(row[0] for row in cur.fetchall())
                    unset_keys = sorted(key for key, value in config_values.items() if value is None)
                    if unset_keys:
                        cur.execute(
                            f"DELETE FROM {DEFAULT_CONFIG_TABLE} "
                            "WHERE key = ANY(%s) AND value = 'None' RETURNING key",
                            (unset_keys,),
                        )
                        removed_keys.extend(sorted(row[0] for row in cur.fetchall()))
                conn.commit()
        except Exception:
            self.logger.warning("Unable to prune obsolete setup config values", exc_info=True)
            raise

        if removed_keys:
            self.logger.info(
                "Removed %d obsolete app_config parameter(s): %s",
                len(removed_keys),
                ", ".join(removed_keys),
            )
        return removed_keys

    def _is_argon2_password_hash(self, value):
        return isinstance(value, str) and value.startswith('$argon2')

    def cast_value(self, default_value, stored_value):
        if isinstance(default_value, bool):
            return str(stored_value).strip().lower() in ("1", "true", "yes", "on")
        if isinstance(default_value, int):
            try:
                return int(stored_value)
            except ValueError:
                return default_value
        if isinstance(default_value, float):
            try:
                return float(stored_value)
            except ValueError:
                return default_value
        if isinstance(default_value, (list, dict)):
            try:
                return json.loads(stored_value)
            except Exception:
                return default_value
        return stored_value

    def cast_config_value(self, key, default_value, stored_value):
        if key in ('AUTH_ENABLED', 'OIDC_VERIFY_TLS'):
            return str(stored_value).strip().lower() not in ('0', 'false', 'no', 'off')
        return self.cast_value(default_value, stored_value)

    def format_value(self, value):
        if isinstance(value, (list, dict)):
            return json.dumps(value)
        return str(value)

    def is_persistable_value(self, value):
        if value is None or isinstance(value, (bool, int, float, str)):
            return True
        if isinstance(value, (list, dict)):
            try:
                return self.cast_value(value, self.format_value(value)) == value
            except Exception:
                return False
        return False

    def save_config_values(self, values, *, clear_oidc_config=False, invalidate_oidc_sessions=False):
        if not isinstance(values, dict):
            raise TypeError("Expected a dictionary of config values")
        try:
            import config as _config

            media_keys = getattr(_config, 'MEDIASERVER_CONFIG_KEYS', frozenset())
        except Exception:
            if clear_oidc_config:
                raise
            media_keys = frozenset()
        values = {k: v for k, v in values.items() if k not in media_keys}
        oidc_keys = list(_config._OIDC_PROVIDER_DEFAULTS) if clear_oidc_config else []
        if clear_oidc_config:
            values = {k: v for k, v in values.items() if k not in oidc_keys}
            values['OIDC_ENABLED'] = False
        if 'OIDC_ENABLED' in values:
            values = {'OIDC_ENABLED': values['OIDC_ENABLED'], **values}
        if not values:
            return
        self.ensure_table()
        try:
            with self.get_connection() as conn:
                with conn.cursor() as cur:
                    for key, value in values.items():
                        if (
                            key == 'AUDIOMUSE_PASSWORD'
                            and isinstance(value, str)
                            and value
                            and value != '********'
                            and not self._is_argon2_password_hash(value)
                        ):
                            try:
                                value = self._password_hasher.hash(value)
                            except argon2_exceptions.HashingError:
                                self.logger.exception(
                                    "Unable to hash AUDIOMUSE_PASSWORD"
                                )
                                raise
                        cur.execute(
                            f"INSERT INTO {DEFAULT_CONFIG_TABLE} (key, value) VALUES (%s, %s) "
                            f"ON CONFLICT (key) DO UPDATE SET value = EXCLUDED.value, updated_at = CURRENT_TIMESTAMP",
                            (key, self.format_value(value)),
                        )
                    if clear_oidc_config:
                        cur.execute(f"DELETE FROM {DEFAULT_CONFIG_TABLE} WHERE key = ANY(%s)", (oidc_keys,))  # nosec B608 - table name is a module constant; values are bound params
                    if clear_oidc_config or invalidate_oidc_sessions:
                        cur.execute(
                            "UPDATE audiomuse_users SET password_changed_at = "
                            "GREATEST(password_changed_at, %s) WHERE password_hash LIKE %s",
                            (datetime.datetime.now(datetime.timezone.utc).replace(tzinfo=None, microsecond=0), 'oidc:%'),
                        )
                conn.commit()
        except Exception:
            self.logger.warning("Unable to save setup config values", exc_info=True)
            raise
        try:
            import config

            config.refresh_config()
        except Exception:
            self.logger.warning('Failed to refresh config after saving values', exc_info=True)

    def delete_config_values(self, keys):
        if not keys:
            return
        try:
            with self.get_connection() as conn:
                with conn.cursor() as cur:
                    cur.execute(
                        f"DELETE FROM {DEFAULT_CONFIG_TABLE} WHERE key = ANY(%s)", (list(keys),)
                    )
                conn.commit()
        except Exception:
            self.logger.warning("Unable to delete setup config values", exc_info=True)
            raise

    def get_all_fields(self, config_module):
        raw = self.get_raw_overrides()
        fields = []
        oidc_defaults = getattr(config_module, '_OIDC_PROVIDER_DEFAULTS', {})
        oidc_disabled = not getattr(config_module, 'OIDC_ENABLED', False)
        for name, default_value in sorted(vars(config_module).items()):
            if not name.isupper() or name.startswith("_"):
                continue
            value = raw.get(name, None)
            if oidc_disabled and name in oidc_defaults:
                default_value = value = oidc_defaults[name]
                overridden = False
            elif name == 'OIDC_ENABLED' and oidc_disabled:
                value = False
                overridden = name in raw
            elif value is not None:
                value = self.cast_config_value(name, default_value, value)
                overridden = True
            else:
                value = default_value
                overridden = False
            fields.append(
                {
                    "name": name,
                    "default": self.format_value(default_value),
                    "value": self.format_value(value),
                    "type": type(default_value).__name__,
                    "overridden": overridden,
                }
            )
        return fields


setup_manager = SetupManager()

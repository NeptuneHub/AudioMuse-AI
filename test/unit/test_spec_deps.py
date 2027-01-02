# AudioMuse-AI - https://github.com/NeptuneHub/AudioMuse-AI
# Copyright (C) 2025 NeptuneHub
# SPDX-License-Identifier: AGPL-3.0-only
#
# This program is free software: you can redistribute it and/or modify it under
# the terms of the GNU Affero General Public License v3.0. See the LICENSE file
# in the project root or <https://github.com/NeptuneHub/AudioMuse-AI/blob/main/LICENSE>

"""Unit tests for the standalone build metadata closure helpers.

The tests use fake distribution objects to verify requirements recursion,
markers, transitive dependencies, module filtering, and excluded distributions
without needing PyInstaller or a full standalone environment.

Main Features:
* requirement file includes and markers are applied
* transitive requirements are followed
* build-only, container-only, excluded, namespace-sibling, and unbundled
  distributions are omitted
"""

import importlib.util
import os
import sys
import types
from pathlib import PurePosixPath
from types import SimpleNamespace

_REPO_ROOT = os.path.normpath(os.path.join(os.path.dirname(__file__), '..', '..'))
_SPEC_PATH = os.path.join(_REPO_ROOT, 'scripts', 'standalone', 'spec_deps.py')


def _load_spec_deps():
    spec = importlib.util.spec_from_file_location('spec_deps_under_test', _SPEC_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _dist(name, requires=(), files=()):
    return SimpleNamespace(
        metadata={'Name': name},
        version='1.0.0',
        requires=list(requires),
        files=[PurePosixPath(path) for path in files],
        read_text=lambda filename: '',
    )


def test_requirement_names_follows_includes_and_markers(tmp_path):
    module = _load_spec_deps()
    (tmp_path / 'common.txt').write_text(
        'requests==2.33.1\n'
        'gunicorn==25.3.0\n'
        'ignored; sys_platform == "win32"\n',
        encoding='utf-8',
    )
    reqs = tmp_path / 'linux.txt'
    reqs.write_text(
        '-r common.txt\n'
        'waitress==3.0.2\n'
        '--requirement=extra.txt\n',
        encoding='utf-8',
    )
    (tmp_path / 'extra.txt').write_text('pgserver==0.1.4\n', encoding='utf-8')

    names = module.requirement_names(str(reqs))

    assert names == ['requests', 'gunicorn', 'waitress', 'pgserver']


def test_runtime_distributions_follows_transitive_and_excludes(tmp_path):
    module = _load_spec_deps()
    reqs = tmp_path / 'linux.txt'
    reqs.write_text(
        'requests==2.33.1\n'
        'gunicorn==25.3.0\n'
        'pyinstaller==6.22.2\n'
        'excluded-pkg==1.0.0\n',
        encoding='utf-8',
    )
    installed = {
        'requests': _dist(
            'requests',
            ['urllib3>=1', 'brotli; extra == "brotli"'],
            files=['requests/__init__.py'],
        ),
        'urllib3': _dist('urllib3', files=['urllib3/__init__.py']),
        'gunicorn': _dist('gunicorn', files=['gunicorn/__init__.py']),
        'pyinstaller': _dist('pyinstaller', files=['PyInstaller/__init__.py']),
        'excluded-pkg': _dist('excluded-pkg', files=['excluded_pkg/__init__.py']),
    }

    runtime = module.runtime_distributions(
        str(reqs),
        {'requests', 'urllib3', 'gunicorn', 'pyinstaller', 'excluded_pkg'},
        excludes=['excluded-pkg'],
        installed=installed,
    )

    names = [dist.metadata['Name'] for dist in runtime]
    assert names == ['requests', 'urllib3']


def test_runtime_distributions_keeps_runtime_excludes_only_requested(tmp_path):
    module = _load_spec_deps()
    reqs = tmp_path / 'linux.txt'
    reqs.write_text('waitress==3.0.2\n', encoding='utf-8')
    installed = {
        'waitress': _dist('waitress', ['setuptools'], files=['waitress/__init__.py']),
        'setuptools': _dist('setuptools', files=['setuptools/__init__.py']),
    }

    runtime = module.runtime_distributions(
        str(reqs), {'waitress', 'setuptools'}, installed=installed
    )

    assert [dist.metadata['Name'] for dist in runtime] == ['waitress']


def test_runtime_distributions_follows_transitive_dependencies_of_unbundled_parents(tmp_path):
    module = _load_spec_deps()
    reqs = tmp_path / 'linux.txt'
    reqs.write_text('unused-parent==1.0.0\n', encoding='utf-8')
    installed = {
        'unused-parent': _dist(
            'unused-parent', ['urllib3>=1'], files=['unused_parent/__init__.py']
        ),
        'urllib3': _dist('urllib3', files=['urllib3/__init__.py']),
    }

    runtime = module.runtime_distributions(
        str(reqs), {'urllib3'}, installed=installed
    )

    assert [dist.metadata['Name'] for dist in runtime] == ['urllib3']


def test_runtime_distributions_omits_unbundled_and_namespace_siblings(tmp_path):
    module = _load_spec_deps()
    reqs = tmp_path / 'linux.txt'
    reqs.write_text(
        'requests==2.33.1\n'
        'flask-cors==6.0.2\n'
        'sympy==1.13.1\n'
        'google-auth==2.63.7\n'
        'google-genai==1.57.0\n'
        'googleapis-common-protos==1.76.0\n'
        'protobuf==6.33.6\n',
        encoding='utf-8',
    )
    installed = {
        'requests': _dist('requests', files=['requests/__init__.py']),
        'flask-cors': _dist('flask-cors', files=['flask_cors/__init__.py']),
        'sympy': _dist('sympy', files=['sympy/__init__.py']),
        'google-auth': _dist('google-auth', files=['google/auth/__init__.py']),
        'google-genai': _dist('google-genai', files=['google/genai/__init__.py']),
        'googleapis-common-protos': _dist(
            'googleapis-common-protos', files=['google/api/annotations_pb2.py']
        ),
        'protobuf': _dist('protobuf', files=['google/protobuf/__init__.py']),
    }

    runtime = module.runtime_distributions(
        str(reqs),
        {'requests', 'google', 'google.protobuf', 'google.protobuf.any'},
        installed=installed,
    )

    assert [dist.metadata['Name'] for dist in runtime] == ['protobuf', 'requests']


def test_collected_modules_reads_pure_extension_and_python_data_entries():
    module = _load_spec_deps()
    pure = [('requests', '/x/requests.py', 'PYMODULE'), ('google.protobuf', '/x/p.py', 'PYMODULE')]
    binaries = [
        ('psycopg2/_psycopg.so', '/x/_psycopg.so', 'EXTENSION'),
        ('numpy.libs/libfoo.so', '/x/libfoo.so', 'BINARY'),
    ]
    datas = [
        ('flask_cors/__init__.py', '/x/__init__.py', 'DATA'),
        ('static/app.js', '/x/app.js', 'DATA'),
    ]

    modules = module.collected_modules(pure, binaries, datas)

    assert modules == {
        'requests', 'google.protobuf', 'psycopg2._psycopg', 'flask_cors',
    }


def test_metadata_datas_copies_only_bundled_distributions(tmp_path, monkeypatch):
    module = _load_spec_deps()
    copied = []

    def copy_metadata(name):
        copied.append(name)
        return [(f'/site/{name}-1.0.0.dist-info', f'{name}-1.0.0.dist-info')]

    pyinstaller = types.ModuleType('PyInstaller')
    pyinstaller.__path__ = []
    utils = types.ModuleType('PyInstaller.utils')
    utils.__path__ = []
    hooks = types.ModuleType('PyInstaller.utils.hooks')
    hooks.copy_metadata = copy_metadata
    monkeypatch.setitem(sys.modules, 'PyInstaller', pyinstaller)
    monkeypatch.setitem(sys.modules, 'PyInstaller.utils', utils)
    monkeypatch.setitem(sys.modules, 'PyInstaller.utils.hooks', hooks)
    reqs = tmp_path / 'linux.txt'
    reqs.write_text('requests==2.33.1\nflask-cors==6.0.2\n', encoding='utf-8')
    installed = {
        'requests': _dist('requests', files=['requests/__init__.py']),
        'flask-cors': _dist('flask-cors', files=['flask_cors/__init__.py']),
    }

    entries = module.metadata_datas(str(reqs), {'requests'}, installed=installed)

    assert copied == ['requests']
    assert entries == [('/site/requests-1.0.0.dist-info', 'requests-1.0.0.dist-info')]

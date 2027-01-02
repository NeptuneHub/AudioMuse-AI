# AudioMuse-AI - https://github.com/NeptuneHub/AudioMuse-AI
# Copyright (C) 2025 NeptuneHub
# SPDX-License-Identifier: AGPL-3.0-only
#
# This program is free software: you can redistribute it and/or modify it under
# the terms of the GNU Affero General Public License v3.0. See the LICENSE file
# in the project root or <https://github.com/NeptuneHub/AudioMuse-AI/blob/main/LICENSE>

"""End-to-end test of the real musicnn analysis pipeline.

Loads the actual musicnn ONNX embedding and prediction models and runs
tasks.analysis over real test audio, skipping when the models are absent.

Main Features:
* Verifies the analyzed track output shape (tempo, key, energy, moods).
* Checks mood-vector values against recorded expected numbers.
"""

import sys
import types
from pathlib import Path
import json
import pytest


def _ensure_stubs():
    if 'google.genai' not in sys.modules:
        genai = types.ModuleType('google.genai')

        class _Client:
            def __init__(self, api_key=None, **kwargs):
                self.api_key = api_key
                self.models = self

            def generate_content(self, model=None, contents=None, config=None, **kwargs):
                return types.SimpleNamespace(text='[stubbed google.genai]')

        genai.Client = _Client
        genai.types = types.SimpleNamespace(
            GenerateContentConfig=lambda *a, **k: None, HttpOptions=lambda *a, **k: None
        )
        sys.modules['google.genai'] = genai

    if 'mistralai' not in sys.modules:
        mistral_mod = types.ModuleType('mistralai')

        class Mistral:
            def __init__(self, api_key=None):
                class Chat:
                    def complete(self, *a, **k):
                        message = types.SimpleNamespace(content='[stubbed mistral]')
                        choice = types.SimpleNamespace(message=message)
                        return types.SimpleNamespace(choices=[choice])

                self.chat = Chat()

        mistral_mod.Mistral = Mistral
        sys.modules['mistralai'] = mistral_mod

    if 'ivf' not in sys.modules:
        ivf_mod = types.ModuleType('ivf')
        ivf_mod.Space = types.SimpleNamespace(Cosine=0, Euclidean=1, InnerProduct=2)

        class RecallError(Exception):
            pass

        ivf_mod.RecallError = RecallError

        class _Index:
            def __init__(self, *a, **k):
                self.ef = 0

            @staticmethod
            def load(stream):
                return _Index()

            def save(self, path):
                with open(path, 'wb'):
                    pass

            def add_items(self, arr, ids=None):
                return None

            def get_vector(self, idx):
                import numpy as _np

                return _np.zeros(128, dtype=_np.float32)

            def query(self, vec, k=10):
                return ([], [])

            def __len__(self):
                return 0

        ivf_mod.Index = _Index
        sys.modules['ivf'] = ivf_mod


def _validate_analysis_result(result, expected, track_name, tol=1e-3):
    assert abs(float(result.get('tempo', 0)) - expected['tempo']) <= tol, (
        f"{track_name}: tempo mismatch: {result.get('tempo')} != {expected['tempo']}"
    )
    assert result.get('key') == expected['key'], (
        f"{track_name}: key mismatch: {result.get('key')} != {expected['key']}"
    )
    assert result.get('scale') == expected['scale'], (
        f"{track_name}: scale mismatch: {result.get('scale')} != {expected['scale']}"
    )

    assert 'energy' in result, f"{track_name}: missing feature: energy"
    assert abs(float(result['energy']) - expected['energy']) <= tol, (
        f"{track_name}: feature energy mismatch: {result['energy']} != {expected['energy']}"
    )

    got_moods = result.get('moods', {})
    for mood, exp_val in expected['moods'].items():
        assert mood in got_moods, f"{track_name}: missing mood: {mood}"
        got_val = float(got_moods[mood])
        assert abs(got_val - exp_val) <= tol, (
            f"{track_name}: mood {mood} mismatch: {got_val} != {exp_val}"
        )


@pytest.mark.integration
def test_real_analysis_runs_and_returns_expected_shape():
    project_root = Path(__file__).resolve().parents[2]
    models_dir = project_root / 'test' / 'models'
    required = [
        'musicnn_embedding.onnx',
        'musicnn_prediction.onnx',
    ]
    missing = [p for p in required if not (models_dir / p).exists()]
    if missing:
        pytest.skip(f"Real ONNX models not present in test/models (missing: {missing})")

    try:
        import onnxruntime as ort  # noqa: F401
    except Exception as e:
        pytest.skip(f"onnxruntime not importable in this environment: {e}")

    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))
    _ensure_stubs()

    import importlib

    analysis = importlib.import_module('tasks.analysis')
    importlib.reload(analysis)

    from config import MOOD_LABELS

    model_paths = {
        'embedding': str(models_dir / 'musicnn_embedding.onnx'),
        'prediction': str(models_dir / 'musicnn_prediction.onnx'),
    }

    print('Models exist:')
    for k, p in model_paths.items():
        print(f"  {k}: {Path(p).exists()} -> {p}")

    test_tracks = [
        {
            'path': project_root
            / 'test'
            / 'songs'
            / 'Art Flower - Art Flower - Creamy Snowflakes.mp3',
            'name': 'Art Flower - Art Flower - Creamy Snowflakes.mp3',
            'expected': {
                "tempo": 75.0,
                "key": "D",
                "scale": "minor",
                "moods": {
                    "rock": 0.185021,
                    "pop": 0.080325,
                    "alternative": 0.071312,
                    "indie": 0.066003,
                    "electronic": 0.078103,
                    "female vocalists": 0.067793,
                    "dance": 0.008861,
                    "00s": 0.010936,
                    "alternative rock": 0.028718,
                    "jazz": 0.064319,
                    "beautiful": 0.030888,
                    "metal": 0.023314,
                    "chillout": 0.059290,
                    "male vocalists": 0.010173,
                    "classic rock": 0.038539,
                    "soul": 0.020210,
                    "indie rock": 0.019573,
                    "Mellow": 0.020554,
                    "electronica": 0.024215,
                    "80s": 0.035975,
                    "folk": 0.033078,
                    "90s": 0.020828,
                    "chill": 0.016005,
                    "instrumental": 0.161503,
                    "punk": 0.006938,
                    "oldies": 0.015959,
                    "blues": 0.017529,
                    "hard rock": 0.016944,
                    "ambient": 0.100563,
                    "acoustic": 0.011628,
                    "experimental": 0.029647,
                    "female vocalist": 0.007843,
                    "guitar": 0.021048,
                    "Hip-Hop": 0.002867,
                    "70s": 0.015889,
                    "party": 0.001499,
                    "country": 0.051079,
                    "easy listening": 0.022297,
                    "sexy": 0.003551,
                    "catchy": 0.002378,
                    "funk": 0.005793,
                    "electro": 0.004090,
                    "heavy metal": 0.010880,
                    "Progressive rock": 0.092211,
                    "60s": 0.011094,
                    "rnb": 0.003498,
                    "indie pop": 0.010048,
                    "sad": 0.009568,
                    "House": 0.002899,
                    "happy": 0.001812,
                },
                "energy": 0.6611433029174805,
                "danceable": 0.09910931438207626,
                "aggressive": 0.021448878571391106,
                "happy": 0.06873109191656113,
                "party": 0.045930881053209305,
                "relaxed": 0.9612494111061096,
                "sad": 0.8027413487434387,
            },
        },
        {
            'path': project_root
            / 'test'
            / 'songs'
            / "Aaron Dunn - Minuet - Notebook for Anna Magdalena.mp3",
            'name': 'Aaron Dunn - Minuet - Notebook for Anna Magdalena.mp3',
            'expected': {
                "tempo": 125.0,
                "key": "G",
                "scale": "major",
                "moods": {
                    "rock": 0.109948,
                    "pop": 0.053608,
                    "alternative": 0.048254,
                    "indie": 0.062280,
                    "electronic": 0.040084,
                    "female vocalists": 0.063263,
                    "dance": 0.006586,
                    "00s": 0.008067,
                    "alternative rock": 0.014214,
                    "jazz": 0.243648,
                    "beautiful": 0.025976,
                    "metal": 0.011866,
                    "chillout": 0.022234,
                    "male vocalists": 0.009236,
                    "classic rock": 0.032236,
                    "soul": 0.023841,
                    "indie rock": 0.014875,
                    "Mellow": 0.025529,
                    "electronica": 0.013291,
                    "80s": 0.024821,
                    "folk": 0.116026,
                    "90s": 0.011125,
                    "chill": 0.011366,
                    "instrumental": 0.173116,
                    "punk": 0.009836,
                    "oldies": 0.016168,
                    "blues": 0.034013,
                    "hard rock": 0.009279,
                    "ambient": 0.042684,
                    "acoustic": 0.043210,
                    "experimental": 0.036884,
                    "female vocalist": 0.009899,
                    "guitar": 0.034843,
                    "Hip-Hop": 0.003702,
                    "70s": 0.024788,
                    "party": 0.001462,
                    "country": 0.018829,
                    "easy listening": 0.020469,
                    "sexy": 0.002649,
                    "catchy": 0.002073,
                    "funk": 0.008723,
                    "electro": 0.006673,
                    "heavy metal": 0.007367,
                    "Progressive rock": 0.060786,
                    "60s": 0.013079,
                    "rnb": 0.005497,
                    "indie pop": 0.010749,
                    "sad": 0.010918,
                    "House": 0.003544,
                    "happy": 0.002924,
                },
                "energy": 0.24952411651611328,
                "danceable": 0.017882201820611954,
                "aggressive": 0.000734207103960216,
                "happy": 0.006147411186248064,
                "party": 0.00013406496145762503,
                "relaxed": 0.9952480792999268,
                "sad": 0.980929970741272,
            },
        },
        {
            'path': project_root
            / 'test'
            / 'songs'
            / "Michael Hawley - Sonata 'Waldstein', Op. 53 - II. Introduzione-Adagio molto.mp3",
            'name': "Michael Hawley - Sonata 'Waldstein', Op. 53 - II. Introduzione-Adagio molto.mp3",
            'expected': {
                "tempo": 104.16666666666667,
                "key": "F#",
                "scale": "major",
                "moods": {
                    "rock": 0.186850,
                    "pop": 0.061271,
                    "alternative": 0.086016,
                    "indie": 0.099690,
                    "electronic": 0.064595,
                    "female vocalists": 0.067825,
                    "dance": 0.011037,
                    "00s": 0.012544,
                    "alternative rock": 0.035859,
                    "jazz": 0.122420,
                    "beautiful": 0.029624,
                    "metal": 0.020931,
                    "chillout": 0.025778,
                    "male vocalists": 0.011827,
                    "classic rock": 0.044669,
                    "soul": 0.026789,
                    "indie rock": 0.034321,
                    "Mellow": 0.024577,
                    "electronica": 0.020159,
                    "80s": 0.024938,
                    "folk": 0.072117,
                    "90s": 0.018250,
                    "chill": 0.011852,
                    "instrumental": 0.134919,
                    "punk": 0.038130,
                    "oldies": 0.012524,
                    "blues": 0.028552,
                    "hard rock": 0.021484,
                    "ambient": 0.073099,
                    "acoustic": 0.032345,
                    "experimental": 0.056979,
                    "female vocalist": 0.009415,
                    "guitar": 0.019976,
                    "Hip-Hop": 0.013033,
                    "70s": 0.022176,
                    "party": 0.001921,
                    "country": 0.015309,
                    "easy listening": 0.015066,
                    "sexy": 0.003444,
                    "catchy": 0.002661,
                    "funk": 0.007920,
                    "electro": 0.009397,
                    "heavy metal": 0.013974,
                    "Progressive rock": 0.063196,
                    "60s": 0.014300,
                    "rnb": 0.007659,
                    "indie pop": 0.013262,
                    "sad": 0.015385,
                    "House": 0.006003,
                    "happy": 0.002330,
                },
                "energy": 0.34370046854019165,
                "danceable": 0.07516419887542725,
                "aggressive": 0.07692281156778336,
                "happy": 0.015692999586462975,
                "party": 0.0005335173336789012,
                "relaxed": 0.9905794858932495,
                "sad": 0.9709755182266235,
            },
        },
    ]

    tol = 1e-3

    for track_info in test_tracks:
        track_path = track_info['path']
        track_name = track_info['name']
        expected = track_info['expected']

        if not track_path.exists():
            print(f'\n{track_name} not present in test/; skipping.')
            continue

        print(f'\n=== Analyzing: {track_name} ===')

        result, embedding = analysis.analyze_track(
            str(track_path), MOOD_LABELS, model_paths
        )

        try:
            print(f'\n{track_name} analysis result:')
            print(json.dumps(result, indent=2))
        except Exception:
            print(f'\n{track_name} analysis result (repr):')
            print(repr(result))

        assert result is not None, f'{track_name}: analyze_track returned None for analysis_result'
        assert isinstance(result, dict), f'{track_name}: result is not a dict'
        assert 'moods' in result and isinstance(result['moods'], dict), (
            f'{track_name}: moods missing or invalid'
        )

        assert embedding is not None, f'{track_name}: analyze_track returned None for embedding'
        assert hasattr(embedding, 'shape') and embedding.ndim == 1, (
            f'{track_name}: expected 1-D embedding, got ndim={getattr(embedding, "ndim", None)}'
        )
        emb_dim = int(embedding.shape[0])
        print(f'{track_name}: embedding dimension = {emb_dim}')
        assert emb_dim > 0, f'{track_name}: Unexpected embedding dimension: {emb_dim}'

        _validate_analysis_result(result, expected, track_name, tol)
        print(f'{track_name}: OK All validations passed')

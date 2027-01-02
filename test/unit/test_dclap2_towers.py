# AudioMuse-AI - https://github.com/NeptuneHub/AudioMuse-AI
# Copyright (C) 2025 NeptuneHub
# SPDX-License-Identifier: AGPL-3.0-only
#
# This program is free software: you can redistribute it and/or modify it under
# the terms of the GNU Affero General Public License v3.0. See the LICENSE file
# in the project root or <https://github.com/NeptuneHub/AudioMuse-AI/blob/main/LICENSE>

"""The DCLAP2 audio and text towers as the app feeds and reads them.

Main Features:
* The shipped tokenizer gives the GPT-2 ids the text tower was trained on, start and
  end included, keeps both on a text cut at 256 tokens and reads the spelling of a
  special token as plain text
* The text tower is fed the ids alone, a batch padded to its longest text
* Every mood has its own scale: the average song scores 0.5, scores stay in 0..1 and
  one hundredth of cosine is still visible in the two decimals stored
* A static-shape build pins the batch axis to one and the time axis to the frames of
  one 10 second piece
* Every image, workflow and native build fetches exactly the two files config.py loads
"""

import os
from unittest.mock import MagicMock

import numpy as np
import pytest

import config
from tasks import clap_analyzer

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
START, END, PAD = 50259, 50257, 50258


@pytest.fixture(scope='module')
def tokenizer():
    return clap_analyzer._load_tokenizer()


@pytest.mark.parametrize('text,ids', [
    ('calm piano song', [9948, 76, 19132, 3496]),
    ('Calm Piano', [9771, 76, 46605]),
    ('', []),
])
def test_a_text_becomes_its_gpt2_ids_between_start_and_end(tokenizer, text, ids):
    assert tokenizer.encode(text).ids == [START, *ids, END]


def test_a_long_text_is_cut_at_256_tokens_and_keeps_its_start_and_end(tokenizer):
    ids = tokenizer.encode('word ' * 400).ids
    assert len(ids) == 256
    assert ids[0] == START and ids[-1] == END


def test_the_spelling_of_a_special_token_is_plain_text(tokenizer):
    ids = tokenizer.encode('<|eos|> <|pad|> <|endoftext|>').ids
    assert not {START, END, PAD, 50256} & set(ids[1:-1])


def test_the_text_tower_gets_the_ids_alone_padded_to_the_longest_text(tokenizer, monkeypatch):
    session = MagicMock()
    session.run.side_effect = lambda _names, feed: [np.full((len(feed['ids']), 512), 2.0, dtype=np.float32)]
    monkeypatch.setattr(config, 'CLAP_ENABLED', True)
    monkeypatch.setattr(clap_analyzer, '_text_session', session)
    monkeypatch.setattr(clap_analyzer, '_tokenizer', tokenizer)
    vectors = clap_analyzer.get_text_embeddings_batch(['calm piano song', 'x'])
    feed = session.run.call_args.args[1]
    assert list(feed) == ['ids'] and feed['ids'].dtype == np.int64
    assert feed['ids'].tolist() == [[START, 9948, 76, 19132, 3496, END], [START, 87, END, PAD, PAD, PAD]]
    assert np.linalg.norm(vectors, axis=1) == pytest.approx([1.0, 1.0])


def _scores(cosine):
    song = np.array([cosine, 0.0], dtype=np.float32)
    words = {label: np.array([1.0, 0.0], dtype=np.float32) for label in config.OTHER_FEATURE_LABELS}
    return clap_analyzer.compute_other_features_from_clap(song, words)


def test_every_mood_label_has_its_own_scale():
    assert set(clap_analyzer._MOODS) == set(config.OTHER_FEATURE_LABELS)


@pytest.mark.parametrize('label', config.OTHER_FEATURE_LABELS)
def test_the_average_song_scores_one_half_and_a_hundredth_of_cosine_shows(label):
    _words, slope, offset = clap_analyzer._MOODS[label]
    average = (0.5 - offset) / slope
    assert 0.15 < average < 0.25
    assert _scores(average)[label] == pytest.approx(0.5, abs=1e-5)
    assert _scores(average + 0.01)[label] >= 0.56


def test_mood_scores_never_leave_zero_to_one():
    for cosine in (-1.0, 0.0, 1.0):
        assert all(0.0 <= score <= 1.0 for score in _scores(cosine).values())


def test_the_label_cache_asks_for_the_words_of_each_mood(monkeypatch, tmp_path):
    asked = []
    monkeypatch.setattr(config, 'CLAP_ENABLED', True)
    monkeypatch.setattr(config, 'CLAP_OTHER_FEATURES_CACHE_DIR', str(tmp_path))
    monkeypatch.setattr(clap_analyzer, '_label_text_embeddings_cache', None)
    monkeypatch.setattr(
        clap_analyzer, 'get_text_embeddings_batch',
        lambda texts: asked.extend(texts) or np.eye(len(texts), 512, dtype=np.float32),
    )
    labels = clap_analyzer.get_or_cache_other_feature_text_embeddings()
    assert list(labels) == config.OTHER_FEATURE_LABELS
    assert asked == [clap_analyzer._MOODS[label][0] for label in config.OTHER_FEATURE_LABELS]


def test_a_static_shape_build_pins_the_batch_to_one_and_the_time_to_one_piece(tmp_path):
    onnx = pytest.importorskip('onnx')
    pytest.importorskip('onnxruntime')
    shape = ['batch', 1, 128, 'time_frames']
    mel = onnx.helper.make_tensor_value_info('mel_spectrogram', onnx.TensorProto.FLOAT, shape)
    out = onnx.helper.make_tensor_value_info('embedding', onnx.TensorProto.FLOAT, shape)
    graph = onnx.helper.make_graph(
        [onnx.helper.make_node('Identity', ['mel_spectrogram'], ['embedding'])], 'g', [mel], [out]
    )
    path = tmp_path / 'audio.onnx'
    onnx.save(onnx.helper.make_model(graph), str(path))
    pinned = onnx.load_from_string(clap_analyzer._prepared_model_bytes(str(path)))
    dims = pinned.graph.input[0].type.tensor_type.shape.dim
    assert [d.dim_value for d in dims] == [1, 1, 128, 1001]


@pytest.mark.parametrize('path', [
    'Dockerfile',
    'Dockerfile-noavx2',
    '.github/actions/download-models/action.yml',
    'scripts/standalone/assemble_model.py',
    'native-build/windows/download_models.bat',
    'native-build/native_common/child_env.py',
])
def test_every_build_ships_exactly_the_two_towers_the_app_loads(path):
    with open(os.path.join(REPO_ROOT, path), encoding='utf-8') as handle:
        source = handle.read()
    for model in ('dclap2_audio_best.onnx', 'dclap2_text_best.onnx'):
        assert model in source
    for retired in ('model_epoch_36', 'clap_text_model', 'huggingface_models'):
        assert retired not in source


def test_the_settings_default_to_the_two_towers():
    with open(os.path.join(REPO_ROOT, 'config.py'), encoding='utf-8') as handle:
        source = handle.read()
    assert '"CLAP_AUDIO_MODEL_PATH", "/app/model/dclap2_audio_best.onnx"' in source
    assert '"CLAP_TEXT_MODEL_PATH", "/app/model/dclap2_text_best.onnx"' in source


@pytest.mark.parametrize('path', [
    '.github/workflows/build-linux.yml',
    '.github/workflows/build-macos.yml',
    '.github/workflows/build-windows.yml',
])
def test_the_native_workflows_ask_for_the_dclap2_release(path):
    with open(os.path.join(REPO_ROOT, path), encoding='utf-8') as handle:
        assert 'DCLAP_RELEASE: v2' in handle.read()

# AudioMuse-AI - https://github.com/NeptuneHub/AudioMuse-AI
# Copyright (C) 2025 NeptuneHub
# SPDX-License-Identifier: AGPL-3.0-only
#
# This program is free software: you can redistribute it and/or modify it under
# the terms of the GNU Affero General Public License v3.0. See the LICENSE file
# in the project root or <https://github.com/NeptuneHub/AudioMuse-AI/blob/main/LICENSE>

"""Export the lyrics student and its Whisper encoder to ONNX.

Offline build tool (torch + transformers + onnx) that turns a checkpoint of
``train_lyrics_student.py train --first`` into ``lyrics_student_v2.onnx``,
the graph ``lyrics/student_onnx.py`` runs after the Whisper encoder. The graph
holds the two students, their gateway, the join of the windows and the way back
to the space of the lyrics vectors, so the app gets a finished embedding. Tested
with Python 3.12, torch 2.13, transformers 5.27, onnx 1.22, onnxscript 0.7 and
onnxruntime 1.28.

Main Features:
* One run is one song: ``frames`` (windows, 750, 768), ``used`` (frames with
  sound in each window) and ``title`` (its GTE vector, zeros when unknown) give
  ``embedding`` (768 numbers) and ``singing`` (0 to 1, the surest window).
* Dynamic INT8 weights per channel with a reduced range, as in the GTE export:
  CPUs without VNNI would otherwise saturate and give other vectors.
* The notes the exporter leaves in the file (source folders of the machine that
  made it) are removed.
* ``lyrics_encoder_v2.onnx`` is the frozen Whisper-small encoder made faster: from
  the layer JOIN_AT on it works on the mean of every two time steps, which the
  students did with its answer anyway, its attention is one operation, and its
  input can be shorter than 30 seconds (any multiple of 4 mel frames). It keeps
  its 32-bit weights: the same file runs on CPU and GPU.
* ``--output`` is a folder with both files, the whole content of
  ``lyrics_model_student_v2.tar.gz``.
"""

from __future__ import annotations

import argparse
import os
import sys

import train_lyrics_student as trainer

STUDENT_FILE = 'lyrics_student_v2.onnx'
ENCODER_FILE = 'lyrics_encoder_v2.onnx'
OPSET = 18
JOIN_AT = 4
HEADS = 12


def load_pair(checkpoint: str, whisper: str):
    import torch

    kept = torch.load(checkpoint, map_location='cpu', weights_only=False)
    if not (kept.get('first') and kept.get('slots') and kept.get('title')):
        raise SystemExit('This tool exports two students: train with --first, --decoder and --titles.')
    small = {name: value.shape for name, value in trainer.part_of(kept['head'], 'first').items()}
    stack = small['enter.1.weight'][1] // trainer.DIM
    layers = 1 + max(int(name.split('.')[2]) for name in small if name.startswith('mix.layers.'))
    first = trainer.build_head(small['questions'][1], layers, 0.0, stack)
    words = trainer.load_words(whisper, kept['layers'], kept['slots'], 0.0)
    second = trainer.build_head(kept['width'], kept['layers'], 0.0, kept['stack'], words=words, title=True)
    pair = trainer.build_pair(first, second)
    pair.load_state_dict(kept['head'])
    return pair.eval(), torch.as_tensor(kept['centre']).float(), float(kept['reach'])


def build_song(pair, centre, reach: float):
    import torch
    from torch import nn

    class Song(nn.Module):
        def __init__(self):
            super().__init__()
            self.pair = pair
            self.register_buffer('centre', centre)

        def forward(self, frames, used, title):
            empty = torch.arange(frames.shape[1])[None] >= used[:, None]
            name = title[None].expand(frames.shape[0], -1)
            vector, gate, _, pieces, sings = self.pair(frames, empty, name)
            one, two = (
                nn.functional.normalize((said * torch.sigmoid(sure)[:, None]).sum(dim=0), dim=0)
                for said, sure in ((pieces, sings), (vector, gate))
            )
            second = self.pair.second
            two = nn.functional.normalize(two + second.guess(second.known(title[None]))[0], dim=0)
            told = nn.functional.normalize(one + torch.sigmoid(self.pair.gateway) * two, dim=0)
            return nn.functional.normalize(self.centre + reach * told, dim=0), torch.sigmoid(gate).amax(dim=0)

    return Song().eval().requires_grad_(False)


def export_song(song, path: str) -> None:
    import torch

    torch.backends.mha.set_fastpath_enabled(False)
    example = (torch.randn(3, 750, trainer.DIM), torch.tensor([750, 750, 400]), torch.randn(trainer.DIM))
    windows = torch.export.Dim('windows', min=1, max=trainer.MAX_WINDOWS)
    torch.onnx.export(
        song, example, path, dynamo=True, opset_version=OPSET, external_data=False,
        input_names=['frames', 'used', 'title'], output_names=['embedding', 'singing'],
        dynamic_shapes=({0: windows}, {0: windows}, None),
    )


def build_encoder(whisper: str):
    import torch
    from torch import nn
    from transformers import WhisperModel

    encoder = WhisperModel.from_pretrained(
        whisper, dtype=torch.float32, attn_implementation='sdpa', use_kernels=False
    ).encoder

    class Encoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = encoder

        def forward(self, mel):
            hidden = nn.functional.gelu(encoder.conv2(nn.functional.gelu(encoder.conv1(mel)))).transpose(1, 2)
            hidden = hidden + encoder.embed_positions.weight[: hidden.shape[1]][None]
            for number, layer in enumerate(encoder.layers):
                if number == JOIN_AT:
                    hidden = hidden.reshape(1, -1, 2, trainer.DIM).mean(dim=2)
                near, look = layer.self_attn_layer_norm(hidden), layer.self_attn
                seen = torch.onnx.ops.symbolic(
                    'com.microsoft::MultiHeadAttention', (look.q_proj(near), look.k_proj(near), look.v_proj(near)),
                    {'num_heads': HEADS}, dtype=torch.float32, shape=near.shape, version=1,
                )
                hidden = hidden + look.out_proj(seen)
                hidden = hidden + layer.fc2(nn.functional.gelu(layer.fc1(layer.final_layer_norm(hidden))))
            return encoder.layer_norm(hidden)

    return Encoder().eval().requires_grad_(False)


def export_encoder(encoder, path: str) -> None:
    import torch

    frames = torch.export.Dim('frames', min=2, max=750)
    torch.onnx.export(
        encoder, (torch.randn(1, 80, 2400),), path, dynamo=True, opset_version=OPSET, external_data=False,
        input_names=['input_features'], output_names=['heard'], dynamic_shapes=({2: 4 * frames},),
    )


def without_notes(message) -> None:
    for field, value in message.ListFields():
        if field.name in ('doc_string', 'metadata_props'):
            message.ClearField(field.name)
        elif field.type == field.TYPE_MESSAGE:
            for part in value if field.is_repeated else [value]:
                without_notes(part)


def tidy(path: str) -> None:
    import onnx

    model = onnx.load(path)
    without_notes(model)
    model.graph.ClearField('value_info')
    onnx.save(model, path)


def quantize(source: str, target: str) -> None:
    from onnxruntime.quantization import QuantType, quantize_dynamic

    tidy(source)
    quantize_dynamic(source, target, weight_type=QuantType.QInt8, per_channel=True, reduce_range=True)
    tidy(target)


def name_lengths(path: str) -> None:
    import onnx

    model = onnx.load(path)
    model.graph.input[0].type.tensor_type.shape.dim[2].dim_param = 'mel_steps'
    model.graph.output[0].type.tensor_type.shape.dim[1].dim_param = 'frames'
    onnx.save(model, path)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split('\n', 1)[0])
    parser.add_argument('--checkpoint', required=True, help='.pt file of the two students')
    parser.add_argument('--whisper', required=True, help='folder of the openai/whisper-small weights')
    parser.add_argument('--output', required=True, help='folder to fill, for example model/lyrics-student-onnx')
    parser.add_argument('--keep-fp32', action='store_true', help='also keep the student before the INT8 step')
    args = parser.parse_args(argv)

    os.makedirs(args.output, exist_ok=True)
    student = os.path.join(args.output, STUDENT_FILE)
    encoder = os.path.join(args.output, ENCODER_FILE)
    export_song(build_song(*load_pair(args.checkpoint, args.whisper)), student + '.fp32')
    quantize(student + '.fp32', student)
    export_encoder(build_encoder(args.whisper), encoder)
    tidy(encoder)
    name_lengths(encoder)
    for path in (student, encoder):
        print(f'{path}: {os.path.getsize(path) / 1e6:.0f} MB', flush=True)
    if not args.keep_fp32:
        os.remove(student + '.fp32')
    return 0


if __name__ == '__main__':
    sys.exit(main())

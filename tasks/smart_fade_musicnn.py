# AudioMuse-AI - https://github.com/NeptuneHub/AudioMuse-AI
# Copyright (C) 2025 NeptuneHub
# SPDX-License-Identifier: AGPL-3.0-only

"""Share MusiCNN's two wide spectral convolutions across overlapping patches.

Main Features:
* Split the embedding graph at its two spectral convolutions: run them once
  over a whole window's mel frames (BLOCK_FRAMES at a time), the rest per
  patch. Only the published model (EMBEDDING_SHA256) is split.
* The published graph reshapes the input and its normalization to
  [batch, 1, 187, 96]; the split keeps that axis order for any frame count.
* A patch's first and last EDGE_FRAMES convolutions see the patch's own zero
  padding, so those edges run again on six-frame inputs to match a patch
  heard alone.
* The window's blocks run on SPECTRUM_THREADS threads, each the same call.
"""

from concurrent.futures import ThreadPoolExecutor

import numpy as np

INPUT = 'model/Placeholder:0'
OUTPUT = 'model/dense/BiasAdd:0'
SPECTRAL = ('model/Squeeze:0', 'model/Squeeze_1:0')
EMBEDDING_SHA256 = 'a48ad887950a557aefbb4dcddf58ad4802213ff5fc6fb51eda3507cd797bb9b0'
EDGE_FRAMES = 3
BLOCK_FRAMES = 512
SPECTRUM_THREADS = 2


def _graphs(path):
    import onnx
    from onnx import helper, numpy_helper

    extractor = onnx.utils.Extractor(onnx.shape_inference.infer_shapes(onnx.load(path)))
    front = extractor.extract_model([INPUT], list(SPECTRAL))
    rest = extractor.extract_model([INPUT, *SPECTRAL], [OUTPUT])

    before_norm = 'model/batch_normalization/cond/FusedBatchNorm_1__107:0'
    after_norm = 'model/conv2d/Conv2D__8:0'
    nodes = []
    for node in front.graph.node:
        output = node.output[0]
        if output == before_norm:
            nodes.append(helper.make_node('Unsqueeze', [INPUT, 'spectral_channel'], [before_norm]))
        elif output == after_norm:
            nodes.append(helper.make_node('Identity', [node.input[0]], [after_norm]))
        elif output != 'model/ExpandDims:0':
            nodes.append(node)
    front.graph.ClearField('node')
    front.graph.node.extend(nodes)
    inputs = {name for node in nodes for name in node.input}
    kept = [tensor for tensor in front.graph.initializer if tensor.name in inputs]
    front.graph.ClearField('initializer')
    front.graph.initializer.extend(kept)
    front.graph.initializer.append(numpy_helper.from_array(np.array([1], dtype=np.int64), 'spectral_channel'))
    front.graph.ClearField('value_info')
    front.graph.input[0].type.tensor_type.shape.dim[1].dim_param = 'frames'
    for output in front.graph.output:
        output.type.tensor_type.shape.dim[2].dim_param = 'frames'
    return front.SerializeToString(), rest.SerializeToString()


class SharedSpectralEmbedding:
    def __init__(self, path, options):
        from onnxruntime import InferenceSession

        front, rest = _graphs(path)
        self.front = InferenceSession(front, options, providers=['CPUExecutionProvider'])
        self.rest = InferenceSession(rest, options, providers=['CPUExecutionProvider'])

    def spectrum(self, mel):
        def block(start):
            begin = max(0, start - EDGE_FRAMES)
            end = min(len(mel), start + BLOCK_FRAMES + EDGE_FRAMES)
            first = start - begin
            last = first + min(BLOCK_FRAMES, len(mel) - start)
            return [found[0, :, first:last].copy() for found in self.front.run(None, {INPUT: mel[None, begin:end]})]

        with ThreadPoolExecutor(max_workers=SPECTRUM_THREADS, thread_name_prefix='smart-fade-spectrum') as pool:
            blocks = list(pool.map(block, range(0, len(mel), BLOCK_FRAMES)))
        return [np.concatenate(parts, axis=1) for parts in zip(*blocks)]

    def embed(self, spectrum, starts, patches):
        edge = EDGE_FRAMES
        width = 2 * edge
        edges = np.concatenate([patches[:, :width], patches[:, -width:]], axis=0)
        fixed = self.front.run(None, {INPUT: edges})
        at = starts[:, None] + np.arange(patches.shape[1])
        features = []
        for whole, boundary in zip(spectrum, fixed):
            frames = whole[:, at].transpose(1, 0, 2).copy()
            frames[:, :, :edge] = boundary[:len(patches), :, :edge]
            frames[:, :, -edge:] = boundary[len(patches):, :, -edge:]
            features.append(frames)
        return self.rest.run(None, dict(zip((INPUT, *SPECTRAL), (patches, *features))))[0]

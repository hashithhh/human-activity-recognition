"""Proof that temporal attention truly operates across the frame axis.

The temporal branch is a Conv3D with kernel (3, 1, 1) and 'same' padding, so
after ONE dual-attention block a perturbation of frame t must influence
frames t-1 and t+1 but NOT frames further away, while a purely per-frame
(spatial-only) operation would influence no other frame at all.
"""

import numpy as np
import tensorflow as tf
from tensorflow.keras.layers import Input
from tensorflow.keras.models import Model

from stad_convbilstm_ucf11 import (
    FRAMES_PER_VIDEO,
    build_full_model,
    dual_attention_block,
    spatial_temporal_attention,
)

T, H, W, C = 6, 8, 8, 4


def _block_model(fn):
    inp = Input(shape=(T, H, W, C))
    return Model(inp, fn(inp))


def _per_frame_diff(model, x_ref, frame_to_perturb):
    x_mod = x_ref.copy()
    x_mod[0, frame_to_perturb] += 0.5
    y_ref = model.predict(x_ref, verbose=0)
    y_mod = model.predict(x_mod, verbose=0)
    return np.abs(y_ref - y_mod).reshape(T, -1).max(axis=1)


def test_temporal_receptive_field_crosses_frames():
    np.random.seed(0)
    tf.random.set_seed(0)
    model = _block_model(dual_attention_block)
    # random (non-zero) weights so attention maps are not degenerate
    for w in model.weights:
        w.assign(tf.random.normal(w.shape, stddev=0.5))

    diff = _per_frame_diff(model, np.random.rand(1, T, H, W, C).astype("float32"), 2)

    assert diff[2] > 1e-6, "perturbed frame must change"
    assert diff[1] > 1e-8, "frame t-1 must feel the temporal 3x1x1 kernel"
    assert diff[3] > 1e-8, "frame t+1 must feel the temporal 3x1x1 kernel"
    assert diff[0] < 1e-8, "frame t-2 is outside a single 3x1x1 receptive field"
    assert diff[5] < 1e-8, "frame t+3 is outside a single 3x1x1 receptive field"


def test_sta_block_has_temporal_and_spatial_conv3d():
    model = _block_model(spatial_temporal_attention)
    kernels = sorted(
        tuple(l.kernel_size) for l in model.layers if l.__class__.__name__ == "Conv3D"
    )
    assert (3, 1, 1) in kernels, "temporal conv (paper Fig. 3) missing"
    assert (1, 3, 3) in kernels, "spatial conv (paper Fig. 3) missing"


def test_frame_to_frame_dependency_learned_end_to_end():
    """Reordering frames must change the full model's prediction (temporal
    information flows into the output); a bag-of-frames model would not."""
    np.random.seed(1)
    tf.random.set_seed(1)
    model = build_full_model(img_size=32)
    x = np.random.rand(1, FRAMES_PER_VIDEO, 32, 32, 3).astype("float32")
    x_reversed = x[:, ::-1].copy()
    p1 = model.predict(x, verbose=0)[0]
    p2 = model.predict(x_reversed, verbose=0)[0]
    assert np.abs(p1 - p2).max() > 1e-7

"""Model construction and forward-pass tests."""

import numpy as np

from stad_convbilstm_ucf11 import CLASS_NAMES, FRAMES_PER_VIDEO, build_full_model


def test_model_builds_at_paper_resolution():
    model = build_full_model(img_size=224)
    assert model.count_params() > 0
    assert model.input_shape == (None, FRAMES_PER_VIDEO, 224, 224, 3)
    class_shape, feature_shape = model.output_shape
    assert class_shape == (None, len(CLASS_NAMES))
    assert feature_shape == (None, 256)


def test_forward_pass_softmax():
    model = build_full_model(img_size=32)
    x = np.random.rand(2, FRAMES_PER_VIDEO, 32, 32, 3).astype("float32")
    probs, features = model.predict(x, verbose=0)
    assert probs.shape == (2, len(CLASS_NAMES))
    assert features.shape == (2, 256)
    np.testing.assert_allclose(probs.sum(axis=1), 1.0, atol=1e-5)
    assert (probs >= 0).all()


def test_conv_stack_matches_paper():
    """8 conv layers in pairs of 8/32/32/64 filters, all 3x3 (paper 3.1)."""
    model = build_full_model(img_size=32)
    conv2d_filters = []
    for layer in model.layers:
        inner = getattr(layer, "layer", None)
        if inner is not None and inner.__class__.__name__ == "Conv2D":
            assert inner.kernel_size == (3, 3)
            conv2d_filters.append(inner.filters)
    assert conv2d_filters == [8, 8, 32, 32, 32, 32, 64, 64]


def test_bilstm_structure_matches_paper():
    """3 bidirectional LSTM layers x 32 units (3 forward + 3 backward)."""
    model = build_full_model(img_size=32)
    bidirectional = [l for l in model.layers if l.__class__.__name__ == "Bidirectional"]
    assert len(bidirectional) == 3
    for layer in bidirectional:
        assert layer.forward_layer.units == 32
        assert layer.backward_layer.units == 32

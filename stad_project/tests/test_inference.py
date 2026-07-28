"""Inference tests: weight save/load round-trip and metadata auto-loading."""

import json
import os

import numpy as np

from stad_convbilstm_ucf11 import (
    CLASS_NAMES,
    FRAMES_PER_VIDEO,
    METADATA_FILENAME,
    build_full_model,
    load_metadata,
    write_metadata,
)

IMG = 32


def test_weight_save_load_roundtrip(tmp_path):
    model = build_full_model(img_size=IMG)
    x = np.random.rand(1, FRAMES_PER_VIDEO, IMG, IMG, 3).astype("float32")
    probs_before = model.predict(x, verbose=0)[0]

    weights = str(tmp_path / "weights.h5")
    model.save_weights(weights)

    reloaded = build_full_model(img_size=IMG)
    reloaded.load_weights(weights)
    probs_after = reloaded.predict(x, verbose=0)[0]

    np.testing.assert_allclose(probs_before, probs_after, atol=1e-6)


def test_metadata_written_and_autoloaded(tmp_path):
    write_metadata(img_size=IMG, batch_size=2, epochs=1, learning_rate=1e-4,
                   output_dir=str(tmp_path))
    meta_path = tmp_path / METADATA_FILENAME
    assert meta_path.exists()

    with open(meta_path, encoding="utf-8") as handle:
        metadata = json.load(handle)
    for key in ("img_size", "sequence_length", "class_names", "num_classes",
                "batch_size", "epochs", "learning_rate", "dropout",
                "model_version", "training_date", "git_commit", "dataset"):
        assert key in metadata, f"metadata missing {key}"
    assert metadata["img_size"] == IMG
    assert metadata["class_names"] == CLASS_NAMES
    assert metadata["sequence_length"] == FRAMES_PER_VIDEO

    # load_metadata resolves the json sitting next to a weights file
    loaded = load_metadata(str(tmp_path / "best_model.h5"))
    assert loaded is not None and loaded["img_size"] == IMG


def test_prediction_confidences_valid(tmp_path):
    model = build_full_model(img_size=IMG)
    x = np.random.rand(2, FRAMES_PER_VIDEO, IMG, IMG, 3).astype("float32")
    probs = model.predict(x, verbose=0)[0]
    assert probs.shape == (2, len(CLASS_NAMES))
    np.testing.assert_allclose(probs.sum(axis=1), 1.0, atol=1e-5)
    top = np.argsort(probs[0])[::-1][:3]
    assert len(set(top)) == 3

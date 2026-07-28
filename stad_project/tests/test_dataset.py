"""Data pipeline tests: frame extraction, validation, split, no zero-filling."""

import glob
import os

import numpy as np
import pytest

from stad_convbilstm_ucf11 import (
    DATA_DIR,
    FRAMES_PER_VIDEO,
    VideoSequence,
    load_video_clip,
    split_dataset,
    video_is_readable,
)

DATASET_PRESENT = os.path.isdir(os.path.join(DATA_DIR, "basketball"))
needs_dataset = pytest.mark.skipif(not DATASET_PRESENT, reason="UCF11 dataset not downloaded")


def _sample_video():
    videos = glob.glob(os.path.join(DATA_DIR, "basketball", "**", "*.mpg"), recursive=True)
    assert videos, "no basketball videos found"
    return videos[0]


@needs_dataset
def test_load_video_clip_shape_and_normalization():
    clip = load_video_clip(_sample_video(), 224)
    assert clip is not None
    assert clip.shape == (FRAMES_PER_VIDEO, 224, 224, 3)
    assert clip.dtype == np.float32
    assert clip.min() >= 0.0 and clip.max() <= 1.0
    assert clip.max() > 0.05, "real video frames should not be near-black everywhere"


def test_corrupt_video_detected(tmp_path):
    corrupt = tmp_path / "corrupt.mpg"
    corrupt.write_bytes(b"this is definitely not a valid mpeg stream" * 100)
    assert not video_is_readable(str(corrupt))
    assert load_video_clip(str(corrupt), 64) is None


@needs_dataset
def test_video_sequence_never_zero_fills(tmp_path):
    """A batch containing an unreadable path must be backfilled from the same
    class - never with a zero tensor."""
    corrupt = tmp_path / "corrupt.mpg"
    corrupt.write_bytes(b"garbage" * 1000)
    good = _sample_video()
    seq = VideoSequence([str(corrupt), good], [0, 0], img_size=64, batch_size=2)
    x, y = seq[0]
    assert x.shape == (2, FRAMES_PER_VIDEO, 64, 64, 3)
    for i in range(2):
        assert np.abs(x[i]).sum() > 0, "zero-filled sample detected"


@needs_dataset
def test_split_is_70_30_stratified():
    train_paths, test_paths, y_train, y_test = split_dataset()
    total = len(train_paths) + len(test_paths)
    ratio = len(test_paths) / total
    assert abs(ratio - 0.30) < 0.01
    assert set(np.unique(y_train)) == set(np.unique(y_test))
    assert not set(map(str, train_paths)) & set(map(str, test_paths))

"""Predict the UCF11 action class of a video with a trained STAD-ConvBi-LSTM.

Model configuration (image size, classes, hyperparameters) is loaded
automatically from the model_metadata.json saved next to the weights during
training - no manual image-size selection is required.
"""

import argparse
import os
import sys

import numpy as np

from stad_convbilstm_ucf11 import (
    CLASS_NAMES,
    DEFAULT_IMG_SIZE,
    build_full_model,
    load_metadata,
    load_video_clip,
)


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUTS_DIR = os.path.join(BASE_DIR, "outputs")


def parse_args():
    parser = argparse.ArgumentParser(description="Predict the UCF11 action in a video.")
    parser.add_argument("video", help="Path to a video file")
    parser.add_argument(
        "--weights",
        default=os.path.join(OUTPUTS_DIR, "best_model.h5"),
        help="Path to model weights saved by training",
    )
    parser.add_argument(
        "--img-size",
        type=int,
        default=None,
        help="Override the image size (normally read from model_metadata.json)",
    )
    parser.add_argument("--top-k", type=int, default=3, help="Number of predictions to show")
    return parser.parse_args()


def resolve_config(args, weights_path):
    metadata = load_metadata(weights_path)
    if args.img_size is not None:
        img_size = args.img_size
        source = "command line override"
    elif metadata is not None:
        img_size = int(metadata["img_size"])
        source = "model_metadata.json"
    else:
        img_size = DEFAULT_IMG_SIZE
        source = f"default ({DEFAULT_IMG_SIZE}); no metadata found next to weights"
    class_names = metadata["class_names"] if metadata else CLASS_NAMES
    return img_size, class_names, source, metadata


def main():
    args = parse_args()
    video_path = os.path.abspath(args.video)
    weights_path = os.path.abspath(args.weights)

    if not os.path.exists(video_path):
        raise FileNotFoundError(f"Video not found: {video_path}")
    if not os.path.exists(weights_path):
        raise FileNotFoundError(
            f"Weights not found: {weights_path}. Train the model first to create outputs/best_model.h5."
        )

    img_size, class_names, source, metadata = resolve_config(args, weights_path)
    print(f"Image size: {img_size} (from {source})")
    if metadata:
        print(f"Model version: {metadata.get('model_version')} trained {metadata.get('training_date')}")

    clip = load_video_clip(video_path, img_size)
    if clip is None:
        raise RuntimeError(f"Could not read frames from video: {video_path}")

    model = build_full_model(num_classes=len(class_names), img_size=img_size)
    model.load_weights(weights_path)

    probabilities = model.predict(np.expand_dims(clip, axis=0), verbose=0)[0][0]
    top_k = max(1, min(args.top_k, len(class_names)))
    top_indices = np.argsort(probabilities)[::-1][:top_k]

    print("\nPrediction")
    print("=" * 40)
    print(f"Video: {video_path}")
    print(f"Predicted action: {class_names[top_indices[0]]}")
    print(f"Confidence: {probabilities[top_indices[0]] * 100:.2f}%")
    print("\nTop predictions:")
    for index in top_indices:
        print(f"  {class_names[index]:22s} {probabilities[index] * 100:6.2f}%")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        raise

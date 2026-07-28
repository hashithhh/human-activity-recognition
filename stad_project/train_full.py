"""Full UCF11 training for STAD-ConvBi-LSTM with paper defaults.

Defaults follow the paper (224x224, 20 frames, 200 epochs, batch 16,
Adam lr=1e-4, dropout 25%, CCE + center loss) and add data augmentation,
class balancing, and an optional in-RAM clip cache that removes the
per-epoch video-decoding cost.

    python train_full.py                       # paper settings, full dataset
    python train_full.py --img-size 64 --epochs 30   # CPU-sized run

Outputs: outputs/best_model.h5, outputs/model_metadata.json,
outputs/training_log.csv, outputs/logs/ (TensorBoard), training curves.
"""

import argparse
import datetime
import os

import numpy as np

from stad_convbilstm_ucf11 import (
    CLASS_NAMES,
    DEFAULT_BATCH_SIZE,
    DEFAULT_EPOCHS,
    DEFAULT_IMG_SIZE,
    DEFAULT_LEARNING_RATE,
    OUTPUTS_DIR,
    PROCESSED_DIR,
    VideoSequence,
    build_clip_cache,
    build_full_model,
    compile_model,
    compute_class_weights,
    configure_gpu,
    evaluate_model,
    set_all_seeds,
    split_dataset,
    write_metadata,
)


def parse_args():
    parser = argparse.ArgumentParser(description="Train STAD-ConvBi-LSTM on the full UCF11 dataset.")
    parser.add_argument("--img-size", type=int, default=DEFAULT_IMG_SIZE)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    parser.add_argument("--learning-rate", type=float, default=DEFAULT_LEARNING_RATE)
    parser.add_argument("--patience", type=int, default=15, help="early-stopping patience")
    parser.add_argument("--no-augment", action="store_true", help="disable data augmentation")
    parser.add_argument("--no-class-weights", action="store_true", help="disable class balancing")
    parser.add_argument("--cache", action="store_true",
                        help="pre-decode all clips into RAM (and processed/clips_<size>.npz)")
    parser.add_argument("--resume", type=str, default=None,
                        help="path to weights to load before training (continue a run)")
    return parser.parse_args()


def main():
    args = parse_args()
    set_all_seeds()
    configure_gpu()
    os.makedirs(OUTPUTS_DIR, exist_ok=True)

    train_paths, test_paths, y_train, y_test = split_dataset()
    print(f"Train: {len(train_paths)} videos | Validation: {len(test_paths)} videos")

    clip_cache = None
    if args.cache:
        cache_file = os.path.join(PROCESSED_DIR, f"clips_{args.img_size}.npz")
        all_paths = np.concatenate([train_paths, test_paths])
        clip_cache = build_clip_cache(all_paths, args.img_size, cache_file=cache_file)

    class_weights = None if args.no_class_weights else compute_class_weights(y_train)
    if class_weights:
        print("Class weights:", {CLASS_NAMES[k]: round(v, 3) for k, v in class_weights.items()})

    train_gen = VideoSequence(
        train_paths, y_train, args.img_size, args.batch_size, shuffle=True,
        augment=not args.no_augment, clip_cache=clip_cache, class_weights=class_weights,
    )
    test_gen = VideoSequence(
        test_paths, y_test, args.img_size, args.batch_size,
        shuffle=False, clip_cache=clip_cache,
    )

    model = build_full_model(num_classes=len(CLASS_NAMES), img_size=args.img_size)
    compile_model(model, learning_rate=args.learning_rate)
    if args.resume:
        model.load_weights(args.resume)
        print(f"Resumed weights from: {args.resume}")
    write_metadata(args.img_size, args.batch_size, args.epochs, args.learning_rate,
                   extra={"augmentation": not args.no_augment,
                          "class_weights": not args.no_class_weights,
                          "training_script": "train_full.py"})

    from tensorflow.keras.callbacks import (
        CSVLogger, EarlyStopping, ModelCheckpoint, ReduceLROnPlateau, TensorBoard,
    )

    best_model_path = os.path.join(OUTPUTS_DIR, "best_model.h5")
    log_dir = os.path.join(OUTPUTS_DIR, "logs",
                           datetime.datetime.now().strftime("run-%Y%m%d-%H%M%S"))
    callbacks = [
        ModelCheckpoint(best_model_path, monitor="val_accuracy", save_best_only=True,
                        save_weights_only=True, verbose=1),
        EarlyStopping(monitor="val_loss", patience=args.patience,
                      restore_best_weights=True, verbose=1),
        ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=5, min_lr=1e-7, verbose=1),
        TensorBoard(log_dir=log_dir, histogram_freq=1),
        CSVLogger(os.path.join(OUTPUTS_DIR, "training_log.csv"), append=False),
    ]
    print(f"TensorBoard logs: {log_dir}")

    history = model.fit(
        train_gen,
        validation_data=test_gen,
        epochs=args.epochs,
        callbacks=callbacks,
        verbose=2,
        workers=0,
        use_multiprocessing=False,
    )

    evaluate_model(model, test_gen, y_test, history)
    model.save_weights(os.path.join(OUTPUTS_DIR, "stad_convbilstm_final.h5"))
    print("\nDONE.")


if __name__ == "__main__":
    main()

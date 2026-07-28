"""STAD-ConvBi-LSTM: Spatio-temporal attention-based deep convolutional Bi-LSTM.

Faithful implementation of Singh & Sharma, J. Vis. Commun. Image R. 110 (2025)
104465, trained on the UCF11 (YouTube Action) dataset.

Architecture (paper Section 3, Table 2):
  Component A: 8 conv layers in 4 pairs (8, 32, 32, 64 filters, 3x3 kernels),
               max pooling after the first 3 pairs, GAP at the end.
  Component B: dual attention after every conv pair - CBAM channel attention
               (Eq. 6-9) fused with spatial (1x3x3) and temporal (3x1x1)
               attention (Eq. 10-14, Fig. 3), residual fusion per Eq. 5.
  Component C: 3 bidirectional LSTM layers, 32 units each (3 fwd + 3 bwd).
Training (paper Section 4.2, Table 1): 224x224x3 input, 20-frame sequences,
  70/30 split, 200 epochs, Adam lr=1e-4, categorical cross-entropy + center
  loss, dropout 25%.

Documented deviations from the paper text (the paper is internally
inconsistent; see README.md "Paper deviations"):
  * Channel-attention MLP uses the standard CBAM channel//ratio reduction.
    The paper states fixed fc1=128/fc2=512 nodes, which cannot be multiplied
    back onto 8-64 channel feature maps as Eq. 9 requires.
  * Conv filters follow Section 3.1 text (8,32,32,64), not Table 1
    (16,32,64,128), matching Table 2's "12 Conv (8 Conv + 4 Atten.)".
  * The center-loss weight/alpha are unspecified in the paper; defaults of
    0.005/0.5 follow Wen et al. (2016) and are configurable via environment.
"""

import datetime
import json
import os
import random
import shutil
import subprocess
import sys
import traceback

import matplotlib

matplotlib.use("Agg")

import cv2
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import tensorflow as tf
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from tensorflow.keras.callbacks import (
    CSVLogger,
    EarlyStopping,
    ModelCheckpoint,
    ReduceLROnPlateau,
    TensorBoard,
)
from tensorflow.keras.layers import (
    Activation,
    Add,
    Bidirectional,
    Concatenate,
    Conv2D,
    Conv3D,
    Dense,
    Dropout,
    Input,
    Lambda,
    LSTM,
    MaxPooling2D,
    Multiply,
    TimeDistributed,
)
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.utils import Sequence
from tensorflow.keras.utils import to_categorical


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
PROCESSED_DIR = os.path.join(BASE_DIR, "processed")
OUTPUTS_DIR = os.path.join(BASE_DIR, "outputs")
CLASS_NAMES = [
    "basketball",
    "biking",
    "diving",
    "golf_swing",
    "horse_riding",
    "soccer_juggling",
    "swing",
    "tennis_swing",
    "trampoline_jumping",
    "volleyball_spiking",
    "walking",
]
VIDEO_EXTENSIONS = (".mpg", ".mpeg", ".mp4", ".avi")
FRAMES_PER_VIDEO = 20
SEED = 42
MODEL_VERSION = "2.0.0"

# Paper defaults (Section 4.2 / Table 1). Every value can be overridden with
# the STAD_* environment variables for smoke tests and small hardware.
DEFAULT_IMG_SIZE = 224
DEFAULT_BATCH_SIZE = 16
DEFAULT_EPOCHS = 200
DEFAULT_LEARNING_RATE = 1e-4
DEFAULT_DROPOUT = 0.25
DEFAULT_CENTER_WEIGHT = 0.005
DEFAULT_CENTER_ALPHA = 0.5
FEATURE_DIM = 256


def get_int_env(name, default):
    value = os.environ.get(name)
    if value in (None, ""):
        return default
    try:
        return int(value)
    except ValueError:
        print(f"Warning: ignoring invalid {name}={value!r}; using {default}.")
        return default


def get_float_env(name, default):
    value = os.environ.get(name)
    if value in (None, ""):
        return default
    try:
        return float(value)
    except ValueError:
        print(f"Warning: ignoring invalid {name}={value!r}; using {default}.")
        return default


def set_all_seeds():
    os.environ["PYTHONHASHSEED"] = str(SEED)
    random.seed(SEED)
    np.random.seed(SEED)
    tf.random.set_seed(SEED)


def configure_gpu():
    gpus = tf.config.list_physical_devices("GPU")
    if gpus:
        for gpu in gpus:
            try:
                tf.config.experimental.set_memory_growth(gpu, True)
            except RuntimeError as exc:
                print(f"GPU memory growth warning: {exc}")
    print(f"GPUs detected: {gpus}")


# ---------------------------------------------------------------------------
# Dataset handling
# ---------------------------------------------------------------------------

SPLIT_CACHE_PATH = os.path.join(PROCESSED_DIR, "split_validated.npz")


def dataset_ready():
    return all(os.path.isdir(os.path.join(DATA_DIR, class_name)) for class_name in CLASS_NAMES)


def run_downloader_if_needed():
    if dataset_ready():
        return
    print("\n[STEP 1] Dataset not found. Running download_dataset.py...")
    script = os.path.join(BASE_DIR, "download_dataset.py")
    result = subprocess.run([sys.executable, script], cwd=BASE_DIR, check=False)
    if result.returncode != 0:
        raise FileNotFoundError("UCF11 dataset could not be downloaded or extracted.")


def find_videos(class_dir):
    videos = []
    for root, _, files in os.walk(class_dir):
        for filename in files:
            if filename.lower().endswith(VIDEO_EXTENSIONS):
                videos.append(os.path.join(root, filename))
    return sorted(videos)


def video_is_readable(video_path):
    """True when OpenCV can open the file and decode at least one frame."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        cap.release()
        return False
    ok, frame = cap.read()
    cap.release()
    return bool(ok) and frame is not None


def read_selected_frame(cap, frame_index, img_size):
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_index))
    ok, frame = cap.read()
    if not ok or frame is None:
        return None
    frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    frame = cv2.resize(frame, (img_size, img_size), interpolation=cv2.INTER_AREA)
    return frame.astype(np.float32) / 255.0


def read_all_available_frames(cap, img_size):
    frames = []
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    while True:
        ok, frame = cap.read()
        if not ok or frame is None:
            break
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frame = cv2.resize(frame, (img_size, img_size), interpolation=cv2.INTER_AREA)
        frames.append(frame.astype(np.float32) / 255.0)
    return frames


def load_video_clip(video_path, img_size):
    """20 uniformly sampled RGB frames, resized and scaled to [0, 1]."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Warning: failed to open video, skipping: {video_path}")
        return None

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frames = []

    if total_frames >= FRAMES_PER_VIDEO:
        indices = np.linspace(0, total_frames - 1, FRAMES_PER_VIDEO, dtype=int)
        for index in indices:
            frame = read_selected_frame(cap, index, img_size)
            if frame is not None:
                frames.append(frame)
    else:
        frames = read_all_available_frames(cap, img_size)

    cap.release()

    if not frames:
        print(f"Warning: video yielded 0 frames, skipping: {video_path}")
        return None

    if len(frames) < FRAMES_PER_VIDEO:
        frames = (frames * ((FRAMES_PER_VIDEO // len(frames)) + 1))[:FRAMES_PER_VIDEO]
    else:
        frames = frames[:FRAMES_PER_VIDEO]

    return np.asarray(frames, dtype=np.float32)


def collect_video_paths(max_samples_per_class=0, validate=True):
    if max_samples_per_class == 1:
        raise ValueError("STAD_MAX_SAMPLES_PER_CLASS must be 0 or at least 2 for stratified train/test split.")

    run_downloader_if_needed()
    video_paths = []
    labels = []
    class_counts = {}
    dropped = []

    for class_index, class_name in enumerate(CLASS_NAMES):
        class_dir = os.path.join(DATA_DIR, class_name)
        class_videos = find_videos(class_dir)
        if max_samples_per_class > 0:
            class_videos = class_videos[:max_samples_per_class]
        if validate:
            readable = []
            for path in class_videos:
                if video_is_readable(path):
                    readable.append(path)
                else:
                    dropped.append(path)
            class_videos = readable
        class_counts[class_name] = len(class_videos)
        video_paths.extend(class_videos)
        labels.extend([class_index] * len(class_videos))

    if dropped:
        print(f"Dropped {len(dropped)} unreadable video(s):")
        for path in dropped:
            print(f"  {path}")

    if not video_paths:
        raise RuntimeError("No videos were found. Check the UCF11 dataset files.")

    missing = [name for name, count in class_counts.items() if count == 0]
    if missing:
        raise RuntimeError(f"No videos found for class folders: {', '.join(missing)}")

    print(f"Total valid videos: {len(labels)} across {len(CLASS_NAMES)} classes")
    print("Class distribution:")
    for class_name in CLASS_NAMES:
        print(f"  {class_name}: {class_counts[class_name]}")

    return np.asarray(video_paths, dtype=object), np.asarray(labels, dtype=np.int32)


def split_dataset(force_rebuild=False, max_samples_per_class=0):
    """Stratified 70/30 train/validation split of pre-validated videos."""
    print("\n[STEP 2] Preparing dataset split...")
    os.makedirs(PROCESSED_DIR, exist_ok=True)

    if force_rebuild and os.path.exists(SPLIT_CACHE_PATH):
        os.remove(SPLIT_CACHE_PATH)

    if os.path.exists(SPLIT_CACHE_PATH) and max_samples_per_class == 0:
        print("Loading cached dataset split.")
        data = np.load(SPLIT_CACHE_PATH, allow_pickle=True)
        return data["train_paths"], data["test_paths"], data["y_train"], data["y_test"]

    paths, y = collect_video_paths(max_samples_per_class=max_samples_per_class)
    test_count = max(len(CLASS_NAMES), int(np.ceil(len(y) * 0.30)))

    train_paths, test_paths, y_train, y_test = train_test_split(
        paths,
        y,
        test_size=test_count,
        stratify=y,
        random_state=SEED,
    )

    if max_samples_per_class == 0:
        np.savez(
            SPLIT_CACHE_PATH,
            train_paths=train_paths,
            test_paths=test_paths,
            y_train=y_train.astype(np.int32),
            y_test=y_test.astype(np.int32),
        )

    return train_paths, test_paths, y_train, y_test


def augment_clip(clip, rng):
    """Clip-consistent augmentation: random horizontal flip, brightness and
    contrast jitter. The same transform is applied to all 20 frames so the
    temporal signal is preserved."""
    if rng.rand() < 0.5:
        clip = clip[:, :, ::-1, :]
    clip = clip + rng.uniform(-0.1, 0.1)
    clip = (clip - 0.5) * rng.uniform(0.8, 1.2) + 0.5
    return np.clip(clip, 0.0, 1.0).astype(np.float32)


def compute_class_weights(labels):
    """Balanced per-class weights: n_samples / (n_classes * class_count)."""
    labels = np.asarray(labels)
    counts = np.bincount(labels, minlength=len(CLASS_NAMES)).astype(np.float64)
    weights = len(labels) / (len(CLASS_NAMES) * np.maximum(counts, 1.0))
    return {index: float(weight) for index, weight in enumerate(weights)}


def build_clip_cache(video_paths, img_size, cache_file=None):
    """Decode every clip once into RAM (optionally persisted to an .npz).
    Turns video decoding from a per-epoch cost into a one-time cost."""
    paths = [str(p) for p in video_paths]
    if cache_file and os.path.exists(cache_file):
        print(f"Loading clip cache: {cache_file}")
        archive = np.load(cache_file)
        cached = {key: archive[key] for key in archive.files}
        if all(str(i) in cached for i in range(len(paths))):
            return {path: cached[str(i)] for i, path in enumerate(paths)}
        print("Clip cache does not match current split; rebuilding.")

    cache = {}
    for i, path in enumerate(paths):
        clip = load_video_clip(path, img_size)
        if clip is not None:
            cache[path] = clip
        if (i + 1) % 200 == 0:
            print(f"  cached {i + 1}/{len(paths)} clips")
    if cache_file:
        np.savez(cache_file, **{str(i): cache[path] for i, path in enumerate(paths) if path in cache})
        print(f"Saved clip cache: {cache_file}")
    return cache


class VideoSequence(Sequence):
    """Lazy batch generator. Unreadable clips are replaced by another sample
    from the same class - zero-filled tensors are never produced.

    Optional: `augment` (train-time flip/brightness/contrast), `clip_cache`
    (path -> decoded clip dict), `class_weights` (emits per-sample weights)."""

    def __init__(self, video_paths, labels, img_size, batch_size, shuffle=False,
                 augment=False, clip_cache=None, class_weights=None):
        self.video_paths = np.asarray(video_paths, dtype=object)
        self.labels = np.asarray(labels, dtype=np.int32)
        self.img_size = img_size
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.augment = augment
        self.clip_cache = clip_cache or {}
        self.class_weights = class_weights
        self.rng = np.random.RandomState(SEED)
        self.indices = np.arange(len(self.video_paths))
        self.on_epoch_end()

    def _load(self, path):
        cached = self.clip_cache.get(str(path))
        if cached is not None:
            return cached
        return load_video_clip(path, self.img_size)

    def __len__(self):
        return int(np.ceil(len(self.video_paths) / self.batch_size))

    def _fallback_clip(self, failed_index):
        label = self.labels[failed_index]
        same_class = np.flatnonzero(self.labels == label)
        for candidate in same_class:
            if candidate == failed_index:
                continue
            clip = load_video_clip(self.video_paths[candidate], self.img_size)
            if clip is not None:
                print(
                    f"Warning: replaced unreadable clip {self.video_paths[failed_index]} "
                    f"with {self.video_paths[candidate]}"
                )
                return clip
        raise RuntimeError(
            f"No readable clip available for class {CLASS_NAMES[label]} "
            f"(failed sample: {self.video_paths[failed_index]})"
        )

    def __getitem__(self, batch_index):
        batch_indices = self.indices[
            batch_index * self.batch_size : (batch_index + 1) * self.batch_size
        ]
        clips = []
        labels = []
        for sample_index in batch_indices:
            clip = self._load(self.video_paths[sample_index])
            if clip is None:
                clip = self._fallback_clip(sample_index)
            if self.augment:
                clip = augment_clip(clip, self.rng)
            clips.append(clip)
            labels.append(self.labels[sample_index])

        x_batch = np.asarray(clips, dtype=np.float32)
        y_batch = to_categorical(labels, num_classes=len(CLASS_NAMES)).astype(np.float32)
        if self.class_weights is not None:
            weights = np.asarray([self.class_weights[int(l)] for l in labels], dtype=np.float32)
            return x_batch, y_batch, weights
        return x_batch, y_batch

    def on_epoch_end(self):
        if self.shuffle:
            np.random.shuffle(self.indices)


# ---------------------------------------------------------------------------
# Component B: dual attention on the (batch, time, H, W, C) tensor
# ---------------------------------------------------------------------------


def channel_attention(input_tensor, ratio=8):
    """Frame-wise CBAM channel attention (paper Eq. 6-9).

    Pools each frame's HxW map (GAP + GMP), pushes both vectors through a
    shared 2-layer MLP, and rescales the input channels (Eq. 9).
    """
    channels = int(input_tensor.shape[-1])

    avg_pool = Lambda(lambda t: tf.reduce_mean(t, axis=[2, 3]))(input_tensor)  # (B,T,C)
    max_pool = Lambda(lambda t: tf.reduce_max(t, axis=[2, 3]))(input_tensor)

    shared_dense_1 = Dense(max(1, channels // ratio), activation="relu", use_bias=False)
    shared_dense_2 = Dense(channels, use_bias=False)

    avg_out = shared_dense_2(shared_dense_1(avg_pool))
    max_out = shared_dense_2(shared_dense_1(max_pool))

    attention = Activation("sigmoid")(Add()([avg_out, max_out]))  # Eq. 8
    attention = Lambda(lambda t: t[:, :, None, None, :])(attention)  # (B,T,1,1,C)

    return Multiply()([input_tensor, attention])  # Eq. 9


def spatial_temporal_attention(att_c):
    """STA block (paper Eq. 10-14, Fig. 3) with a REAL temporal branch.

    Channel-pooled descriptors are convolved by:
      * spatial branch:  Conv3D 1x3x3 - slides over H, W within a frame
      * temporal branch: Conv3D 3x1x1 - slides over the FRAME axis, learning
        frame-to-frame connectivity (Fig. 3)
    Att_ST = (A_S + A_T) * Att_C   (Eq. 14)
    """
    avg_pool = Lambda(lambda t: tf.reduce_mean(t, axis=-1, keepdims=True))(att_c)  # Eq. 11
    max_pool = Lambda(lambda t: tf.reduce_max(t, axis=-1, keepdims=True))(att_c)  # Eq. 10

    concat = Concatenate(axis=-1)([avg_pool, max_pool])  # (B,T,H,W,2)

    spatial = Conv3D(1, kernel_size=(1, 3, 3), padding="same", use_bias=False)(concat)
    spatial = Activation("sigmoid")(spatial)  # Eq. 12

    temporal = Conv3D(1, kernel_size=(3, 1, 1), padding="same", use_bias=False)(concat)
    temporal = Activation("sigmoid")(temporal)  # Eq. 13

    combined = Add()([spatial, temporal])
    return Multiply()([combined, att_c])  # Eq. 14


def dual_attention_block(f_m):
    """F_RM = Att_C + Att_ST + F_M (paper Eq. 5)."""
    att_c = channel_attention(f_m)
    att_st = spatial_temporal_attention(att_c)
    return Add()([att_c, att_st, f_m])


# ---------------------------------------------------------------------------
# Full model: Components A + B + C with center loss (Section 4.2)
# ---------------------------------------------------------------------------


class STADConvBiLSTM(Model):
    """Functional STAD-ConvBi-LSTM with joint CCE + center-loss training.

    Center loss (Wen et al. 2016): L = CCE + w * 0.5 * ||f - c_y||^2. Class
    centers are non-trainable and updated with the standard per-class delta
    rule (learning rate `center_alpha`) after every optimizer step.
    """

    def __init__(self, *args, num_classes=len(CLASS_NAMES), feature_dim=FEATURE_DIM,
                 center_weight=DEFAULT_CENTER_WEIGHT, center_alpha=DEFAULT_CENTER_ALPHA,
                 **kwargs):
        super().__init__(*args, **kwargs)
        self.num_classes = num_classes
        self.center_weight = center_weight
        self.center_alpha = center_alpha
        self.centers = tf.Variable(
            tf.zeros((num_classes, feature_dim)), trainable=False, name="class_centers"
        )
        self.loss_tracker = tf.keras.metrics.Mean(name="loss")
        self.cce_tracker = tf.keras.metrics.Mean(name="cce_loss")
        self.center_tracker = tf.keras.metrics.Mean(name="center_loss")
        self.acc_metric = tf.keras.metrics.CategoricalAccuracy(name="accuracy")

    @property
    def metrics(self):
        return [self.loss_tracker, self.cce_tracker, self.center_tracker, self.acc_metric]

    def _compute_losses(self, y, y_pred, features, sample_weight=None):
        cce_per_sample = tf.keras.losses.categorical_crossentropy(y, y_pred)
        if sample_weight is not None:
            cce = tf.reduce_sum(cce_per_sample * sample_weight) / (
                tf.reduce_sum(sample_weight) + 1e-8
            )
        else:
            cce = tf.reduce_mean(cce_per_sample)
        centers_batch = tf.matmul(y, self.centers)
        diff = features - centers_batch
        center = 0.5 * tf.reduce_mean(tf.reduce_sum(tf.square(diff), axis=1))
        return cce, center, diff

    def train_step(self, data):
        if len(data) == 3:
            x, y, sample_weight = data
        else:
            x, y = data
            sample_weight = None
        with tf.GradientTape() as tape:
            y_pred, features = self(x, training=True)
            cce, center, diff = self._compute_losses(y, y_pred, features, sample_weight)
            total = cce + self.center_weight * center
        grads = tape.gradient(total, self.trainable_variables)
        self.optimizer.apply_gradients(zip(grads, self.trainable_variables))

        counts = tf.reduce_sum(y, axis=0)  # samples per class in the batch
        delta = tf.matmul(y, diff, transpose_a=True) / (counts[:, None] + 1.0)
        self.centers.assign_add(self.center_alpha * delta)

        self.loss_tracker.update_state(total)
        self.cce_tracker.update_state(cce)
        self.center_tracker.update_state(center)
        self.acc_metric.update_state(y, y_pred)
        return {m.name: m.result() for m in self.metrics}

    def test_step(self, data):
        x, y = data
        y_pred, features = self(x, training=False)
        cce, center, _ = self._compute_losses(y, y_pred, features)
        total = cce + self.center_weight * center
        self.loss_tracker.update_state(total)
        self.cce_tracker.update_state(cce)
        self.center_tracker.update_state(center)
        self.acc_metric.update_state(y, y_pred)
        return {m.name: m.result() for m in self.metrics}


def build_full_model(num_classes=len(CLASS_NAMES), img_size=DEFAULT_IMG_SIZE,
                     frames=FRAMES_PER_VIDEO, dropout=DEFAULT_DROPOUT,
                     center_weight=DEFAULT_CENTER_WEIGHT, center_alpha=DEFAULT_CENTER_ALPHA):
    print("\n[STEP 3] Building STAD-ConvBi-LSTM model...")
    inputs = Input(shape=(frames, img_size, img_size, 3))

    # Component A + B: 4 conv pairs, each followed by a dual attention block.
    x = TimeDistributed(Conv2D(8, (3, 3), padding="same", activation="relu"))(inputs)
    x = TimeDistributed(Conv2D(8, (3, 3), padding="same", activation="relu"))(x)
    x = TimeDistributed(MaxPooling2D((2, 2)))(x)
    x = dual_attention_block(x)

    x = TimeDistributed(Conv2D(32, (3, 3), padding="same", activation="relu"))(x)
    x = TimeDistributed(Conv2D(32, (3, 3), padding="same", activation="relu"))(x)
    x = TimeDistributed(MaxPooling2D((2, 2)))(x)
    x = dual_attention_block(x)

    x = TimeDistributed(Conv2D(32, (3, 3), padding="same", activation="relu"))(x)
    x = TimeDistributed(Conv2D(32, (3, 3), padding="same", activation="relu"))(x)
    x = TimeDistributed(MaxPooling2D((2, 2)))(x)
    x = dual_attention_block(x)

    x = TimeDistributed(Conv2D(64, (3, 3), padding="same", activation="relu"))(x)
    x = TimeDistributed(Conv2D(64, (3, 3), padding="same", activation="relu"))(x)
    x = dual_attention_block(x)

    # GAP per frame (paper Section 3.1) -> (B, T, 64) sequence for the LSTM.
    x = Lambda(lambda t: tf.reduce_mean(t, axis=[2, 3]), name="frame_gap")(x)

    # Component C: 3 bi-LSTM layers x 32 units (3 forward + 3 backward LSTMs).
    x = Bidirectional(LSTM(32, return_sequences=True))(x)
    x = Dropout(dropout)(x)
    x = Bidirectional(LSTM(32, return_sequences=True))(x)
    x = Dropout(dropout)(x)
    x = Bidirectional(LSTM(32, return_sequences=False))(x)
    x = Dropout(dropout)(x)

    features = Dense(FEATURE_DIM, activation="relu", name="features")(x)
    features_dropped = Dropout(dropout)(features)
    outputs = Dense(num_classes, activation="softmax", name="class_output")(features_dropped)

    model = STADConvBiLSTM(
        inputs=inputs,
        outputs=[outputs, features],
        name="STAD_ConvBiLSTM",
        num_classes=num_classes,
        feature_dim=FEATURE_DIM,
        center_weight=center_weight,
        center_alpha=center_alpha,
    )
    return model


def compile_model(model, learning_rate=DEFAULT_LEARNING_RATE):
    print("\n[STEP 4] Compiling model...")
    model.compile(optimizer=Adam(learning_rate=learning_rate))
    model.summary()


# ---------------------------------------------------------------------------
# Metadata
# ---------------------------------------------------------------------------

METADATA_FILENAME = "model_metadata.json"


def get_git_commit():
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=BASE_DIR, capture_output=True, text=True, timeout=10
        )
        if result.returncode == 0:
            return result.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        pass
    return "not-a-git-repository"


def write_metadata(img_size, batch_size, epochs, learning_rate, output_dir=OUTPUTS_DIR,
                   extra=None):
    metadata = {
        "model_version": MODEL_VERSION,
        "model_name": "STAD-ConvBi-LSTM",
        "paper": "Singh & Sharma, J. Vis. Commun. Image R. 110 (2025) 104465",
        "dataset": "UCF11 (YouTube Action)",
        "class_names": CLASS_NAMES,
        "num_classes": len(CLASS_NAMES),
        "img_size": img_size,
        "sequence_length": FRAMES_PER_VIDEO,
        "batch_size": batch_size,
        "epochs": epochs,
        "learning_rate": learning_rate,
        "dropout": DEFAULT_DROPOUT,
        "center_loss_weight": get_float_env("STAD_CENTER_WEIGHT", DEFAULT_CENTER_WEIGHT),
        "center_loss_alpha": get_float_env("STAD_CENTER_ALPHA", DEFAULT_CENTER_ALPHA),
        "seed": SEED,
        "training_date": datetime.datetime.now().isoformat(timespec="seconds"),
        "git_commit": get_git_commit(),
    }
    if extra:
        metadata.update(extra)
    os.makedirs(output_dir, exist_ok=True)
    path = os.path.join(output_dir, METADATA_FILENAME)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2)
    print(f"Saved metadata: {path}")
    return metadata


def load_metadata(weights_path):
    """Metadata JSON stored next to a weights file, or None."""
    path = os.path.join(os.path.dirname(os.path.abspath(weights_path)), METADATA_FILENAME)
    if not os.path.exists(path):
        return None
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


# ---------------------------------------------------------------------------
# Training / evaluation
# ---------------------------------------------------------------------------


def train_model(train_paths, test_paths, y_train, y_test, img_size, batch_size, epochs,
                learning_rate=DEFAULT_LEARNING_RATE):
    print("\n[STEP 5] Training model...")
    train_gen = VideoSequence(train_paths, y_train, img_size, batch_size, shuffle=True)
    test_gen = VideoSequence(test_paths, y_test, img_size, batch_size, shuffle=False)

    os.makedirs(OUTPUTS_DIR, exist_ok=True)
    best_model_path = os.path.join(OUTPUTS_DIR, "best_model.h5")
    log_dir = os.path.join(
        OUTPUTS_DIR, "logs", datetime.datetime.now().strftime("run-%Y%m%d-%H%M%S")
    )

    model = build_full_model(
        num_classes=len(CLASS_NAMES),
        img_size=img_size,
        center_weight=get_float_env("STAD_CENTER_WEIGHT", DEFAULT_CENTER_WEIGHT),
        center_alpha=get_float_env("STAD_CENTER_ALPHA", DEFAULT_CENTER_ALPHA),
    )
    compile_model(model, learning_rate=learning_rate)
    write_metadata(img_size, batch_size, epochs, learning_rate)

    callbacks = [
        ModelCheckpoint(
            best_model_path,
            monitor="val_accuracy",
            save_best_only=True,
            save_weights_only=True,
            verbose=1,
        ),
        EarlyStopping(monitor="val_loss", patience=15, restore_best_weights=True, verbose=1),
        ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=5,
            min_lr=1e-7,
            verbose=1,
        ),
        TensorBoard(log_dir=log_dir, histogram_freq=1),
        CSVLogger(os.path.join(OUTPUTS_DIR, "training_log.csv"), append=False),
    ]
    print(f"TensorBoard logs: {log_dir}")

    history = model.fit(
        train_gen,
        validation_data=test_gen,
        epochs=epochs,
        callbacks=callbacks,
        verbose=1,
        workers=0,
        use_multiprocessing=False,
    )
    return model, history, test_gen, y_test


def plot_results(history, y_true, y_pred):
    print("\n[STEP 7] Saving plots...")
    os.makedirs(OUTPUTS_DIR, exist_ok=True)

    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(14, 12))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=CLASS_NAMES,
        yticklabels=CLASS_NAMES,
        linewidths=0.5,
    )
    plt.title("Confusion Matrix - STAD-ConvBi-LSTM on UCF11", fontsize=14, pad=20)
    plt.ylabel("True Label", fontsize=12)
    plt.xlabel("Predicted Label", fontsize=12)
    plt.xticks(rotation=45, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUTS_DIR, "confusion_matrix.png"), dpi=150, bbox_inches="tight")
    plt.close()
    print("Saved: outputs/confusion_matrix.png")

    plt.figure(figsize=(10, 6))
    plt.plot(history.history["accuracy"], label="Training Accuracy", linewidth=2)
    plt.plot(history.history["val_accuracy"], label="Validation Accuracy", linewidth=2)
    plt.title("Training vs Validation Accuracy", fontsize=14)
    plt.xlabel("Epoch", fontsize=12)
    plt.ylabel("Accuracy", fontsize=12)
    plt.legend(fontsize=11)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUTS_DIR, "accuracy_curve.png"), dpi=150)
    plt.close()
    print("Saved: outputs/accuracy_curve.png")

    plt.figure(figsize=(10, 6))
    plt.plot(history.history["loss"], label="Training Loss", linewidth=2)
    plt.plot(history.history["val_loss"], label="Validation Loss", linewidth=2)
    plt.title("Training vs Validation Loss", fontsize=14)
    plt.xlabel("Epoch", fontsize=12)
    plt.ylabel("Loss", fontsize=12)
    plt.legend(fontsize=11)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUTS_DIR, "loss_curve.png"), dpi=150)
    plt.close()
    print("Saved: outputs/loss_curve.png")


def evaluate_model(model, test_gen, y_test, history):
    print("\n[STEP 6] Evaluating model...")
    best_model_path = os.path.join(OUTPUTS_DIR, "best_model.h5")
    if os.path.exists(best_model_path):
        model.load_weights(best_model_path)

    y_pred_prob = model.predict(test_gen, verbose=0)[0]
    y_pred = np.argmax(y_pred_prob, axis=1)
    y_true = np.asarray(y_test, dtype=np.int32)

    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, average="macro", zero_division=0)
    rec = recall_score(y_true, y_pred, average="macro", zero_division=0)
    f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)

    print("\n" + "=" * 50)
    print("     STAD-ConvBi-LSTM EVALUATION RESULTS")
    print("=" * 50)
    print(f"  Accuracy  : {acc:.4f}  ({acc * 100:.2f}%)")
    print(f"  Precision : {prec:.4f}  (macro)")
    print(f"  Recall    : {rec:.4f}  (macro)")
    print(f"  F1-Score  : {f1:.4f}  (macro)")
    print("=" * 50)
    print("\nPer-Class Report:")
    print(classification_report(y_true, y_pred, target_names=CLASS_NAMES, digits=4, zero_division=0))

    plot_results(history, y_true, y_pred)


def save_final_model(model):
    print("\n[STEP 8] Saving final model...")
    final_weights = os.path.join(OUTPUTS_DIR, "stad_convbilstm_final.h5")
    model.save_weights(final_weights)

    print("\nAll outputs saved to outputs/ folder:")
    print("  outputs/best_model.h5")
    print(f"  outputs/{os.path.basename(final_weights)}")
    print(f"  outputs/{METADATA_FILENAME}")
    print("  outputs/training_log.csv")
    print("  outputs/logs/ (TensorBoard)")
    print("  outputs/confusion_matrix.png")
    print("  outputs/accuracy_curve.png")
    print("  outputs/loss_curve.png")
    print("\nDONE.")


def is_oom_error(exc):
    text = str(exc).lower()
    return isinstance(exc, tf.errors.ResourceExhaustedError) or "out of memory" in text or "oom" in text


def train_with_oom_recovery():
    configured_img_size = get_int_env("STAD_IMG_SIZE", DEFAULT_IMG_SIZE)
    configured_batch_size = get_int_env("STAD_BATCH_SIZE", DEFAULT_BATCH_SIZE)
    configured_epochs = get_int_env("STAD_EPOCHS", DEFAULT_EPOCHS)
    learning_rate = get_float_env("STAD_LEARNING_RATE", DEFAULT_LEARNING_RATE)
    max_samples_per_class = get_int_env("STAD_MAX_SAMPLES_PER_CLASS", 0)
    attempts = (
        (configured_img_size, configured_batch_size),
        (min(configured_img_size, 112), max(1, configured_batch_size // 2)),
        (64, max(1, configured_batch_size // 4)),
    )

    for img_size, batch_size in attempts:
        try:
            train_paths, test_paths, y_train, y_test = split_dataset(
                max_samples_per_class=max_samples_per_class,
            )
            model, history, test_gen, y_test = train_model(
                train_paths,
                test_paths,
                y_train,
                y_test,
                img_size=img_size,
                batch_size=batch_size,
                epochs=configured_epochs,
                learning_rate=learning_rate,
            )
            return model, history, test_gen, y_test
        except Exception as exc:
            if is_oom_error(exc):
                print(f"OOM detected at img_size={img_size}, batch_size={batch_size}. Retrying with smaller settings.")
                tf.keras.backend.clear_session()
                continue
            raise
    raise RuntimeError("Training failed after all OOM recovery attempts.")


def ensure_optional_system_tools_note():
    local_unrar = os.path.join(BASE_DIR, "tools", "unrarw64.exe")
    local_7za = os.path.join(BASE_DIR, "tools", "7z2601-extra", "x64", "7za.exe")
    if (
        os.name == "nt"
        and shutil.which("7z") is None
        and shutil.which("unrar") is None
        and not os.path.exists(local_unrar)
        and not os.path.exists(local_7za)
    ):
        print("Warning: 7z/unrar not found on PATH. download_dataset.py will try rarfile extraction if needed.")


def main():
    try:
        print("\n[STEP 0] System preparation...")
        set_all_seeds()
        configure_gpu()
        ensure_optional_system_tools_note()
        os.makedirs(DATA_DIR, exist_ok=True)
        os.makedirs(PROCESSED_DIR, exist_ok=True)
        os.makedirs(OUTPUTS_DIR, exist_ok=True)

        run_downloader_if_needed()
        model, history, test_gen, y_test = train_with_oom_recovery()
        evaluate_model(model, test_gen, y_test, history)
        save_final_model(model)
    except ModuleNotFoundError as exc:
        print(f"Missing Python module: {exc.name}")
        print(f"Install it with: {sys.executable} -m pip install {exc.name}")
        raise
    except Exception:
        traceback.print_exc()
        raise


if __name__ == "__main__":
    main()

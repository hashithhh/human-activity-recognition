"""Streamlit UI for STAD-ConvBi-LSTM activity recognition.

Sections: upload-and-predict, UCF11 dataset browser, dataset evaluation,
and a presentation/demo overview. Reuses the model/inference code in
stad_convbilstm_ucf11.py - no model code is duplicated.

Run with:  streamlit run app.py
"""

import io
import os
import tempfile

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import streamlit as st
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from stad_convbilstm_ucf11 import (
    DATA_DIR,
    build_full_model,
    find_videos,
    load_metadata,
    load_video_clip,
)


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_WEIGHTS = os.path.join(BASE_DIR, "outputs", "best_model.h5")
ALLOWED_TYPES = ["mp4", "avi", "mov", "mpg", "mpeg"]

st.set_page_config(page_title="STAD-ConvBi-LSTM", page_icon="🎬", layout="wide")


@st.experimental_singleton(show_spinner=False)
def load_model_and_metadata(weights_path, weights_mtime):
    """Build the model once per checkpoint; `weights_mtime` busts the cache
    when the weights file is replaced by a new training run."""
    metadata = load_metadata(weights_path)
    if metadata is None:
        raise FileNotFoundError(
            "model_metadata.json not found next to the weights. Re-run training."
        )
    model = build_full_model(
        num_classes=int(metadata["num_classes"]),
        img_size=int(metadata["img_size"]),
    )
    model.load_weights(weights_path)
    return model, metadata


@st.experimental_memo(show_spinner=False)
def discover_dataset():
    """Class folders in data/ that actually contain videos."""
    classes = {}
    if os.path.isdir(DATA_DIR):
        for name in sorted(os.listdir(DATA_DIR)):
            class_dir = os.path.join(DATA_DIR, name)
            if os.path.isdir(class_dir):
                videos = find_videos(class_dir)
                if videos:
                    classes[name] = videos
    return classes


def predict_clip(model, metadata, video_path):
    clip = load_video_clip(video_path, int(metadata["img_size"]))
    if clip is None:
        return None
    return model.predict(np.expand_dims(clip, axis=0), verbose=0)[0][0]


def show_top3(probabilities, class_names):
    top_indices = np.argsort(probabilities)[::-1][:3]
    st.subheader("Top 3 predictions")
    for rank, index in enumerate(top_indices, start=1):
        col_label, col_bar, col_pct = st.columns([2, 3, 1])
        col_label.write(f"{rank}. **{class_names[index]}**")
        col_bar.progress(int(round(probabilities[index] * 100)))
        col_pct.write(f"{probabilities[index] * 100:.2f}%")
    return top_indices


def frame_strip(video_path, img_size=160, count=5):
    clip = load_video_clip(video_path, img_size)
    if clip is None:
        return None
    picks = np.linspace(0, len(clip) - 1, count, dtype=int)
    return [clip[i] for i in picks]


def upload_tab(model, metadata):
    uploaded = st.file_uploader("Upload a video", type=ALLOWED_TYPES)
    if uploaded is None:
        st.info("Upload a short video clip to classify its activity.")
        return
    st.video(uploaded)
    if not st.button("Predict", key="predict_upload"):
        return

    suffix = os.path.splitext(uploaded.name)[1] or ".mp4"
    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as handle:
            handle.write(uploaded.getbuffer())
            temp_path = handle.name
        with st.spinner("Extracting frames and running inference..."):
            probabilities = predict_clip(model, metadata, temp_path)
        if probabilities is None:
            st.error("Could not decode any frames. Please upload a valid video.")
            return
        class_names = metadata["class_names"]
        best = int(np.argmax(probabilities))
        st.success(f"Predicted activity: **{class_names[best]}**")
        st.metric("Confidence", f"{probabilities[best] * 100:.2f}%")
        show_top3(probabilities, class_names)
    except Exception as exc:
        st.error(f"Prediction failed: {exc}")
    finally:
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)


def dataset_tab(model, metadata):
    st.markdown("Test the model on videos straight from the UCF11 dataset — no upload needed.")
    classes = discover_dataset()
    if not classes:
        st.error("No dataset found under `data/`. Run training once to download UCF11.")
        return

    col_class, col_video = st.columns(2)
    selected_class = col_class.selectbox("Select Class", sorted(classes.keys()))
    videos = classes[selected_class]
    labels = [os.path.relpath(v, os.path.join(DATA_DIR, selected_class)) for v in videos]
    selected_index = col_video.selectbox(
        "Select Video", range(len(videos)), format_func=lambda i: labels[i]
    )
    video_path = videos[selected_index]

    if st.button("Load Video", key="load_dataset_video"):
        st.session_state["ds_video"] = video_path

    if st.session_state.get("ds_video") == video_path:
        with st.spinner("Extracting preview frames..."):
            frames = frame_strip(video_path)
        if frames is None:
            st.error("This video could not be decoded.")
            return
        st.image(frames, width=150, caption=[f"frame {i+1}" for i in range(len(frames))])

        if st.button("Predict", key="predict_dataset"):
            with st.spinner("Running inference..."):
                probabilities = predict_clip(model, metadata, video_path)
            if probabilities is None:
                st.error("Prediction failed: video could not be decoded.")
                return
            class_names = metadata["class_names"]
            best = int(np.argmax(probabilities))
            predicted = class_names[best]

            col_gt, col_pred, col_conf = st.columns(3)
            col_gt.metric("Ground Truth", selected_class)
            col_pred.metric("Prediction", predicted)
            col_conf.metric("Confidence", f"{probabilities[best] * 100:.2f}%")
            if predicted == selected_class:
                st.success("✔ Correct")
            else:
                st.error("✘ Incorrect")
            show_top3(probabilities, class_names)


def evaluation_tab(model, metadata):
    st.markdown(
        "Run inference over the dataset and compute accuracy, precision, "
        "recall, F1 and a confusion matrix."
    )
    classes = discover_dataset()
    if not classes:
        st.error("No dataset found under `data/`.")
        return

    scope = st.radio(
        "Evaluation scope",
        ("Sample per class", "Entire dataset"),
        help="The entire dataset is ~1600 videos and takes several minutes on CPU.",
    )
    per_class = None
    if scope == "Sample per class":
        per_class = st.slider("Videos per class", 2, 30, 5)

    if not st.button("Evaluate Entire Dataset" if per_class is None else "Evaluate Sample"):
        return

    class_names = metadata["class_names"]
    name_to_index = {name: i for i, name in enumerate(class_names)}
    tasks = []
    for name, videos in classes.items():
        if name not in name_to_index:
            continue
        chosen = videos if per_class is None else videos[:per_class]
        tasks.extend((path, name_to_index[name]) for path in chosen)

    y_true, y_pred, confidences, failed = [], [], [], 0
    progress = st.progress(0)
    status = st.empty()
    img_size = int(metadata["img_size"])
    batch_paths, batch_labels = [], []

    def flush():
        nonlocal failed
        clips, kept = [], []
        for path, label in zip(batch_paths, batch_labels):
            clip = load_video_clip(path, img_size)
            if clip is None:
                failed += 1
                continue
            clips.append(clip)
            kept.append(label)
        if clips:
            probs = model.predict(np.asarray(clips, dtype=np.float32), verbose=0)[0]
            for label, p in zip(kept, probs):
                y_true.append(label)
                y_pred.append(int(np.argmax(p)))
                confidences.append(float(np.max(p)))
        del batch_paths[:], batch_labels[:]

    for done, (path, label) in enumerate(tasks, start=1):
        batch_paths.append(path)
        batch_labels.append(label)
        if len(batch_paths) == 16:
            flush()
        progress.progress(int(done / len(tasks) * 100))
        status.text(f"Evaluated {done}/{len(tasks)} videos")
    flush()
    progress.progress(100)

    if not y_true:
        st.error("No videos could be evaluated.")
        return

    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, average="macro", zero_division=0)
    rec = recall_score(y_true, y_pred, average="macro", zero_division=0)
    f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
    avg_conf = float(np.mean(confidences))

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Accuracy", f"{acc * 100:.1f}%")
    c2.metric("Precision", f"{prec * 100:.1f}%")
    c3.metric("Recall", f"{rec * 100:.1f}%")
    c4.metric("F1 Score", f"{f1 * 100:.1f}%")
    c5.metric("Avg Confidence", f"{avg_conf * 100:.1f}%")
    if failed:
        st.warning(f"{failed} video(s) could not be decoded and were skipped.")
    if avg_conf < 0.30:
        st.warning(
            "Average confidence is below 30% — the loaded checkpoint looks "
            "undertrained. Run `python train_full.py` to train a real model."
        )

    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(class_names))))
    fig, ax = plt.subplots(figsize=(9, 7))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=class_names, yticklabels=class_names, ax=ax)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Confusion Matrix")
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


def presentation_tab(model, metadata):
    st.markdown("### STAD-ConvBi-LSTM — Presentation Demo")
    left, right = st.columns(2)
    with left:
        st.markdown(
            f"| | |\n|---|---|\n"
            f"| **Model Version** | {metadata.get('model_version', '?')} |\n"
            f"| **Dataset** | {metadata.get('dataset', '?')} |\n"
            f"| **Input Resolution** | {metadata['img_size']}×{metadata['img_size']}×3 |\n"
            f"| **Frames per clip** | {metadata['sequence_length']} |\n"
            f"| **Classes** | {metadata['num_classes']} |\n"
            f"| **Training Date** | {metadata.get('training_date', '?')} |\n"
            f"| **Total Parameters** | {model.count_params():,} |"
        )
    with right:
        st.markdown("**Classes**")
        st.markdown("\n".join(f"- {name}" for name in metadata["class_names"]))

    st.markdown("**Architecture summary**")
    buffer = io.StringIO()
    model.summary(print_fn=lambda line: buffer.write(line + "\n"), line_length=100)
    st.code(buffer.getvalue(), language="text")


def main():
    st.title("STAD-ConvBi-LSTM Activity Recognition")
    st.caption(
        "Spatio-temporal attention-based deep convolutional Bi-LSTM "
        "(Singh & Sharma, 2025) — trained on UCF11 (YouTube Action)."
    )

    if not os.path.exists(DEFAULT_WEIGHTS):
        st.error(
            "Model weights not found at `outputs/best_model.h5`. "
            "Train the model first:\n\n```\npython train_full.py\n```"
        )
        st.stop()

    try:
        with st.spinner("Loading model..."):
            model, metadata = load_model_and_metadata(
                DEFAULT_WEIGHTS, os.path.getmtime(DEFAULT_WEIGHTS)
            )
    except Exception as exc:
        st.error(f"Failed to load the model: {exc}")
        st.stop()

    tab_upload, tab_dataset, tab_eval, tab_demo = st.tabs(
        ["Upload & Predict", "Dataset Testing", "Evaluation", "Presentation Demo"]
    )
    with tab_upload:
        upload_tab(model, metadata)
    with tab_dataset:
        dataset_tab(model, metadata)
    with tab_eval:
        evaluation_tab(model, metadata)
    with tab_demo:
        presentation_tab(model, metadata)


if __name__ == "__main__":
    main()

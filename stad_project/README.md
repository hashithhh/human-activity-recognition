# STAD-ConvBi-LSTM

TensorFlow 2 implementation of:

> Singh, R., & Sharma, A. (2025). **STAD-ConvBi-LSTM: Spatio-temporal attention-based
> deep convolutional Bi-LSTM framework for abnormal activity recognition.**
> *Journal of Visual Communication and Image Representation*, 110, 104465.

Trained on the **UCF11 (YouTube Action)** dataset (11 classes, ~1600 videos).

## Architecture

- **Component A — CNN:** 8 convolution layers in 4 pairs (8, 8 / 32, 32 / 32, 32 / 64, 64
  filters), all 3×3 kernels, max pooling after the first three pairs, per-frame global
  average pooling at the end (paper §3.1, Table 2).
- **Component B — Dual attention** after every conv pair (4 blocks):
  - *Channel attention* (Eq. 6–9): frame-wise GAP + GMP → shared 2-layer MLP → sigmoid → channel rescale (CBAM).
  - *Spatial–temporal attention* (Eq. 10–14, Fig. 3): channel-pooled descriptors →
    **spatial** Conv3D 1×3×3 branch and **temporal** Conv3D 3×1×1 branch that convolves
    **across the frame axis**, fused as `Att_ST = (A_S + A_T) ⊗ Att_C`.
  - Residual fusion `F_RM = Att_C + Att_ST + F_M` (Eq. 5).
- **Component C — Bi-LSTM:** 3 bidirectional LSTM layers × 32 units (3 forward + 3 backward LSTMs).
- **Classifier:** Dense(256, ReLU) feature layer → Dropout(0.25) → Dense(11, softmax).
- **Loss:** categorical cross-entropy + **center loss** (paper §4.2), implemented in a
  custom `train_step`; class centers update with the Wen et al. (2016) delta rule.

Defaults follow the paper: 224×224×3 input, 20-frame sequences, 70/30 stratified split,
200 epochs, batch 16, Adam lr = 1e-4, dropout 25%.

## Installation

```bash
python -m venv stad_env_310          # Python 3.10 recommended (TF 2.10)
stad_env_310\Scripts\activate        # Windows
pip install -r requirements.txt
```

## Dataset preparation

The training script downloads and extracts UCF11 automatically on first run
(`download_dataset.py`, needs ~1 GB in `data/`). All videos are validated with OpenCV
before the split; unreadable files are dropped, never zero-filled.

## Training

```bash
python train_full.py                        # full UCF11, paper defaults (224px, 200 epochs, batch 16)
python train_full.py --img-size 64 --epochs 30 --cache   # CPU-sized run with in-RAM clip cache
python stad_convbilstm_ucf11.py             # legacy all-in-one entry point (same pipeline)
```

`train_full.py` adds data augmentation (clip-consistent random horizontal flip,
brightness ±0.1, contrast 0.8–1.2), balanced class weighting, and `--cache`,
which decodes every video once into RAM/`processed/clips_<size>.npz` so epochs
are compute-bound instead of decode-bound.

Everything is configurable via environment variables (defaults = paper settings):

| Variable | Default | Meaning |
|---|---|---|
| `STAD_IMG_SIZE` | 224 | frame resolution |
| `STAD_BATCH_SIZE` | 16 | batch size |
| `STAD_EPOCHS` | 200 | training epochs |
| `STAD_LEARNING_RATE` | 0.0001 | Adam learning rate |
| `STAD_CENTER_WEIGHT` | 0.005 | center-loss weight λ |
| `STAD_CENTER_ALPHA` | 0.5 | center update rate α |
| `STAD_MAX_SAMPLES_PER_CLASS` | 0 (all) | subset size for smoke tests |

Outputs land in `outputs/`: `best_model.h5` (best val-accuracy weights),
`stad_convbilstm_final.h5`, `model_metadata.json`, `training_log.csv`,
TensorBoard logs under `outputs/logs/`, confusion matrix and accuracy/loss curves.

```bash
tensorboard --logdir outputs/logs
```

## Evaluation

Runs automatically after training: accuracy, macro precision/recall/F1, per-class
report, confusion matrix, and training curves.

## Web UI

```bash
streamlit run app.py
```

Four sections: **Upload & Predict** (drag-and-drop video), **Dataset Testing**
(browse UCF11 by class/video, compare prediction against the ground-truth
folder), **Evaluation** (run inference over a per-class sample or the entire
dataset — accuracy, precision, recall, F1, confusion matrix, average
confidence), and **Presentation Demo** (model card + architecture summary).

## Inference (CLI)

```bash
python predict_video.py path\to\video.mp4
```

Image size and class names are read automatically from `model_metadata.json` saved
next to the weights — no manual configuration. Options: `--weights`, `--top-k`,
`--img-size` (override only).

## Tests

```bash
python -m pytest tests/ -v
```

18 tests cover model construction, the temporal-attention receptive field (proves the
3×1×1 kernel propagates information across frames), dataset loading/validation,
combined-loss gradient flow, NaN-free multi-epoch training, and weight/metadata
round-trips.

## Paper deviations (documented)

The paper is internally inconsistent in places; this implementation makes the
following documented choices:

1. **Channel-attention MLP** uses the standard CBAM `channels // 8` reduction. The
   paper's stated fc1 = 128 / fc2 = 512 nodes cannot be broadcast back onto the 8–64
   channel feature maps that Eq. 9 requires.
2. **Conv filters** follow §3.1 text (8, 32, 32, 64) and Table 2 ("12 Conv = 8 Conv +
   4 Atten."), not Table 1's 16/32/64/128.
3. **Center-loss weight/α** are unspecified in the paper; defaults 0.005/0.5 follow
   Wen et al. (2016) and are configurable.
4. Paper Eq. 12 and Eq. 13 are textually identical; per Fig. 3 the spatial branch uses
   a 1×3×3 kernel and the temporal branch a 3×1×1 kernel, which is what is implemented.
5. Only UCF11/YouTube-Action is wired up (the paper also evaluates UCF50, UCF101,
   HMDB51, Kinetics-600 and a private synthesized dataset).
6. Early stopping (patience 15) and ReduceLROnPlateau are additions not described in
   the paper; disable by editing the callback list for strict replication.
7. Class centers are not persisted in the H5 weight files; they only matter when
   resuming center-loss training, not for inference.

# STAD-ConvBi-LSTM on UCF11

A TensorFlow 2 reproduction of Singh & Sharma (2025), *STAD-ConvBi-LSTM: Spatio-temporal attention-based deep convolutional Bi-LSTM framework for abnormal activity recognition*, J. Vis. Commun. Image R. 110, 104465, trained on UCF11 (11 action classes, ~1,600 videos).

- **Model:** 8 conv layers in 4 pairs, dual channel + spatio-temporal attention after each pair, 3 bidirectional LSTM layers, center loss alongside cross-entropy
- **Tests:** 18 pytest cases, including one that proves the 3×1×1 temporal kernel really mixes information across frames
- **Paper deviations:** 7 documented choices, 3 of them where the paper contradicts itself (MLP sizes that cannot fit Eq. 9, Table 1 vs §3.1 filter counts, Eq. 12 and Eq. 13 printed identically)
- **Tools:** training script with clip caching, CLI inference, and a Streamlit app for upload-and-predict and dataset evaluation

Everything lives in [`stad_project/`](stad_project/). Its [README](stad_project/README.md) covers install, training, evaluation, the web UI and the full list of deviations.

```bash
cd stad_project
pip install -r requirements.txt   # Python 3.10, TensorFlow 2.10
python -m pytest tests/ -v
python train_full.py
```

Dataset extraction needs 7-Zip or unrar on your PATH; `download_dataset.py` falls back to `rarfile` otherwise.

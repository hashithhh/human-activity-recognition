"""Training-step tests: combined CCE + center loss, gradient flow, stability."""

import numpy as np
import tensorflow as tf

from stad_convbilstm_ucf11 import CLASS_NAMES, FRAMES_PER_VIDEO, build_full_model

IMG = 32
N = 4


def _toy_data():
    rng = np.random.RandomState(0)
    x = rng.rand(N, FRAMES_PER_VIDEO, IMG, IMG, 3).astype("float32")
    y = tf.keras.utils.to_categorical(rng.randint(0, len(CLASS_NAMES), N), len(CLASS_NAMES))
    return x, y.astype("float32")


def test_train_step_updates_weights_and_centers():
    model = build_full_model(img_size=IMG)
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-4))
    x, y = _toy_data()

    dense_before = model.get_layer("class_output").kernel.numpy().copy()
    assert float(tf.reduce_sum(tf.abs(model.centers))) == 0.0

    history = model.fit(x, y, epochs=1, batch_size=2, verbose=0)

    assert np.isfinite(history.history["loss"][0])
    assert np.isfinite(history.history["cce_loss"][0])
    assert np.isfinite(history.history["center_loss"][0])
    dense_after = model.get_layer("class_output").kernel.numpy()
    assert np.abs(dense_after - dense_before).max() > 0, "classifier weights did not update"
    assert float(tf.reduce_sum(tf.abs(model.centers))) > 0, "class centers did not update"


def test_combined_loss_gradients_flow_everywhere():
    model = build_full_model(img_size=IMG)
    x, y = _toy_data()
    with tf.GradientTape() as tape:
        y_pred, features = model(tf.constant(x), training=True)
        cce, center, _ = model._compute_losses(tf.constant(y), y_pred, features)
        total = cce + model.center_weight * center
    grads = tape.gradient(total, model.trainable_variables)
    missing = [v.name for v, g in zip(model.trainable_variables, grads) if g is None]
    assert not missing, f"no gradient for: {missing}"
    for variable, grad in zip(model.trainable_variables, grads):
        assert np.isfinite(grad.numpy()).all(), f"non-finite gradient in {variable.name}"


def test_center_loss_is_positive_and_weighted():
    model = build_full_model(img_size=IMG, center_weight=0.01)
    x, y = _toy_data()
    y_pred, features = model(tf.constant(x), training=False)
    cce, center, _ = model._compute_losses(tf.constant(y), y_pred, features)
    assert float(center) > 0
    assert model.center_weight == 0.01


def test_multi_epoch_training_no_nan():
    model = build_full_model(img_size=IMG)
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3))
    x, y = _toy_data()
    history = model.fit(x, y, validation_data=(x, y), epochs=3, batch_size=2, verbose=0)
    for key, values in history.history.items():
        assert np.isfinite(values).all(), f"NaN/inf in {key}: {values}"
    assert "val_loss" in history.history and "val_accuracy" in history.history

"""Train the Mixture Density Network and save it to ``mdn_model.keras``.

Usage::

    python model_train.py                 # train on nba_stats.csv
    python model_train.py --epochs 20     # quicker run
    python model_train.py --log-dir logs  # also write TensorBoard logs

The model maps a player's per-game stat line (see ``data_prep.FEATURES``) to a
mixture of ``N_COMPONENTS`` Gaussians over fantasy points per game.
"""
import argparse
import os
from pathlib import Path

os.environ.setdefault('TF_ENABLE_ONEDNN_OPTS', '0')  # must be set before importing tensorflow

import numpy as np
import tensorflow as tf
from tensorflow.keras import Model, callbacks, layers, optimizers

from data_prep import DEFAULT_CSV, load_stats, prepare_training_data
from utils import N_COMPONENTS, SIGMA_EPS

HIDDEN_UNITS = 128
DEFAULT_MODEL_PATH = Path(__file__).with_name('mdn_model.keras')

_LOG_SQRT_2PI = float(0.5 * np.log(2.0 * np.pi))


def mdn_loss(n_components):
    """Negative log-likelihood of y under the predicted Gaussian mixture.

    ``y_pred`` holds [pi logits | means | log sigmas], each ``n_components``
    wide. Computed in log space with logsumexp for numerical stability.
    """
    def loss(y_true, y_pred):
        # Keras may hand y_true over as (batch,) or (batch, 1); force (batch, 1)
        # so it broadcasts against the (batch, n_components) parameters.
        y_true = tf.reshape(tf.cast(y_true, y_pred.dtype), (-1, 1))

        pi_logits = y_pred[:, :n_components]
        mu = y_pred[:, n_components:2 * n_components]
        log_sigma = y_pred[:, 2 * n_components:3 * n_components]
        sigma = tf.exp(log_sigma) + SIGMA_EPS

        log_pi = tf.nn.log_softmax(pi_logits, axis=1)
        z = (y_true - mu) / sigma
        log_pdf = -0.5 * tf.square(z) - tf.math.log(sigma) - _LOG_SQRT_2PI
        log_prob = tf.reduce_logsumexp(log_pi + log_pdf, axis=1)
        return -tf.reduce_mean(log_prob)
    return loss


def build_model(X, n_components=N_COMPONENTS, hidden_units=HIDDEN_UNITS):
    """Build and compile the MDN. ``X`` is used to fit the input normaliser."""
    norm = layers.Normalization()
    norm.adapt(np.asarray(X, dtype=np.float32))

    inp = layers.Input(shape=(X.shape[1],))
    net = norm(inp)
    net = layers.Dense(hidden_units, activation='relu')(net)
    net = layers.Dense(hidden_units, activation='relu')(net)
    out = layers.Dense(n_components * 3)(net)  # [pi logits | mu | log sigma]

    model = Model(inputs=inp, outputs=out)
    model.compile(optimizer=optimizers.Adam(1e-3), loss=mdn_loss(n_components))
    return model


def train_model(X, y, epochs=80, batch_size=64, validation_split=0.1,
                n_components=N_COMPONENTS, hidden_units=HIDDEN_UNITS,
                seed=42, log_dir=None, verbose=2):
    """Train an MDN on (X, y) and return ``(model, history)``.

    Pass ``log_dir`` to write TensorBoard logs (needs ``pip install tensorboard``).
    """
    tf.keras.utils.set_random_seed(seed)
    X = np.asarray(X, dtype=np.float32)
    y = np.asarray(y, dtype=np.float32)
    # Keras takes the validation split from the *end* of the arrays, and the
    # CSV is sorted by points, so shuffle first to avoid validating only on
    # the lowest scorers.
    order = np.random.default_rng(seed).permutation(len(y))
    X, y = X[order], y[order]

    model = build_model(X, n_components=n_components, hidden_units=hidden_units)
    cbs = [callbacks.TensorBoard(log_dir=str(log_dir))] if log_dir else []
    history = model.fit(
        X, y,
        epochs=epochs,
        batch_size=batch_size,
        validation_split=validation_split,
        callbacks=cbs,
        verbose=verbose,
    )
    return model, history


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--csv', default=str(DEFAULT_CSV), help='input stats CSV')
    parser.add_argument('--out', default=str(DEFAULT_MODEL_PATH), help='where to save the model')
    parser.add_argument('--epochs', type=int, default=80)
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--log-dir', default=None,
                        help='write TensorBoard logs here (requires the tensorboard package)')
    args = parser.parse_args(argv)

    df = load_stats(args.csv)
    X, y = prepare_training_data(df)
    print(f'Training on {len(y)} players, {X.shape[1]} features, {args.epochs} epochs')
    model, history = train_model(X, y, epochs=args.epochs, batch_size=args.batch_size,
                                 seed=args.seed, log_dir=args.log_dir)
    model.save(args.out)
    print(f"Final loss {history.history['loss'][-1]:.3f}, "
          f"val_loss {history.history['val_loss'][-1]:.3f}")
    print(f'Model saved to {args.out}')


if __name__ == '__main__':
    main()

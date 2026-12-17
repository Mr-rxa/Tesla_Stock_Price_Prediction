"""SimpleRNN / LSTM builders and a scikit-learn wrapper for GridSearchCV."""
import os
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
from sklearn.base import BaseEstimator, RegressorMixin
from tensorflow import keras


def build_model(cell, n_features, window=30, units=32, dropout=0.2, lr=0.001):
    layer = {"SimpleRNN": keras.layers.SimpleRNN, "LSTM": keras.layers.LSTM}[cell]
    model = keras.Sequential([
        keras.layers.Input((window, n_features)),
        layer(units),
        keras.layers.Dropout(dropout),
        keras.layers.Dense(3),            # 1, 5 and 10 days ahead together
    ])
    model.compile(optimizer=keras.optimizers.Adam(lr), loss="mse")
    return model


class KerasRNN(RegressorMixin, BaseEstimator):
    def __init__(self, cell="LSTM", units=32, dropout=0.2, lr=0.001, epochs=6, seed=42):
        self.cell, self.units, self.dropout = cell, units, dropout
        self.lr, self.epochs, self.seed = lr, epochs, seed

    def fit(self, X, y):
        keras.utils.set_random_seed(self.seed)
        self.model_ = build_model(self.cell, X.shape[2], X.shape[1],
                                  self.units, self.dropout, self.lr)
        self.model_.fit(X, y, epochs=self.epochs, batch_size=64, verbose=0)
        return self

    def predict(self, X):
        return self.model_(X, training=False).numpy()


def train_final(cell, X_tr, y_tr, X_val, y_val, params, ckpt=None, seed=42):
    keras.utils.set_random_seed(seed)
    model = build_model(cell, X_tr.shape[2], X_tr.shape[1], **params)
    callbacks = [keras.callbacks.EarlyStopping(patience=6, restore_best_weights=True)]
    if ckpt:
        callbacks.append(keras.callbacks.ModelCheckpoint(ckpt, save_best_only=True))
    history = model.fit(X_tr, y_tr, validation_data=(X_val, y_val), epochs=30,
                        batch_size=64, callbacks=callbacks, verbose=0)
    return model, history

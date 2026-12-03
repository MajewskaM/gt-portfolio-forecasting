
"""Model LSTM (Long Short-Term Memory)."""

import setuptools
import numpy as np
import tensorflow as tf

from tensorflow.keras import Sequential
from tensorflow.keras.layers import Input, LSTM, Dense, Dropout
from tensorflow.keras.optimizers import Adam

from src.models.window_model import WindowModel


class LSTMEstimator:
    """Adapter LSTM zgodny z interfejsem WindowModel."""

    def __init__(
        self,
        window,
        units=32,
        dropout=0.1,
        epochs=50,
        batch_size=32,
        learning_rate=0.001,
        seed=42,
    ):
        self.window = window
        self.units = units
        self.dropout = dropout
        self.epochs = epochs
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.seed = seed
        self.model = None

    def _reshape(self, F):
        """
        Zamienia macierz cech na sekwencje dla LSTM.

        Pierwsze W kolumn:
        r(t-1), r(t-2), ..., r(t-W)

        Pozostałe kolumny:
        wartości Google Trends dla dnia t.
        """
        F = np.asarray(F, dtype=np.float32)

        # Przywrócenie chronologicznej kolejności stóp zwrotu.
        returns = F[:, :self.window][:, ::-1]

        # Kształt: (próbki, okno, 1)
        returns = returns[:, :, np.newaxis]

        # GT dostępne w dniu prognozy.
        gt = F[:, self.window:]

        if gt.shape[1] > 0:
            # Dołączamy GT jako dodatkowe cechy każdego kroku.
            gt = np.repeat(
                gt[:, np.newaxis, :],
                self.window,
                axis=1
            )
            return np.concatenate([returns, gt], axis=2)

        return returns

    def fit(self, F, target):
        tf.keras.utils.set_random_seed(self.seed)

        X = self._reshape(F)
        y = np.asarray(target, dtype=np.float32).reshape(-1, 1)

        self.model = Sequential([
            Input(shape=(self.window, X.shape[2])),
            LSTM(self.units),
            Dropout(self.dropout),
            Dense(1)
        ])

        self.model.compile(
            optimizer=Adam(learning_rate=self.learning_rate),
            loss="mse"
        )

        self.model.fit(
            X,
            y,
            epochs=self.epochs,
            batch_size=self.batch_size,
            shuffle=False,
            verbose=0
        )

        return self

    def predict(self, F):
        X = self._reshape(F)
        return self.model.predict(X, verbose=0).ravel()


class Model(WindowModel):
    name = "LSTM"
    scale = True

    grid = [
        {"window": w, "units": u, "dropout": d}
        for w in (5, 10, 20)
        for u in (32, 64)
        for d in (0.1, 0.2)
    ]

    def make_estimator(self, params):
        return LSTMEstimator(
            window=self.window_,
            units=params["units"],
            dropout=params["dropout"],
            epochs=50,
            batch_size=32,
            learning_rate=0.001,
            seed=self.seed,
        )

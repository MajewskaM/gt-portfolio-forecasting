"""
Wspólna część modeli z etapu 3. Uczenie i testowanie jest takie samo jak dla AR z etapu 2:
- cechy dla dnia t: W ostatnich log-zwrotów r_{t-1}, ..., r_{t-W} i cechy GT z dnia t,
- model przewiduje log-zwrot r_t, a prognoza ceny to y_{t-1} * exp(r_t),
- ustawienia z `grid` wybieramy na val (najmniejsze RMSE cen), potem uczymy na train+val.
"""

import numpy as np

from src.models.linear_ar import log_returns


def make_features(returns, X, days, window):
    """Wiersz dla każdego dnia t: [r_{t-1}, ..., r_{t-W}, cechy GT z dnia t]."""
    columns = [returns[days - k] for k in range(1, window + 1)]
    if X is not None:
        columns += list(np.asarray(X, dtype=float)[days].T)
    return np.column_stack(columns)


class WindowModel:
    """Klasa bazowa. W nowym modelu ustawiamy name, grid i make_estimator (ew. scale = True)."""

    name = "model"
    grid = [{"window": 10}]  # "window" = długość okna W, pozostałe klucze trafiają do make_estimator
    scale = False            # True = standaryzacja cech i celu (np. SVR, sieci neuronowe)

    def __init__(self, seed=42):
        self.seed = seed      # ziarno dla modeli losowych, np. random_state=self.seed
        self.params_ = None   # wybrane ustawienia z grid
        self.window_ = None   # wybrana długość okna W
        self.estimator_ = None
        self._scaling = None

    def make_estimator(self, params):
        """Zwraca model z metodami fit(F, target) i predict(F). params = ustawienia z grid bez "window"."""
        raise NotImplementedError

    def label(self, has_gt):
        """Opis modelu w tabeli wyników, np. XGB(window=10, max_depth=3)."""
        settings = ", ".join(f"{k}={v}" for k, v in self.params_.items())
        return f"{self.name}({settings})"

    def _fit_params(self, y, X, params):
        """Uczy model z podanymi ustawieniami na szeregu y."""
        params = dict(params)
        window = params.pop("window")
        r = log_returns(y)
        days = np.arange(window + 1, len(r))  # r[0] to NaN
        F = make_features(r, X, days, window)
        target = r[days]

        self._scaling = None
        if self.scale:
            f_mean, f_std = F.mean(axis=0), F.std(axis=0)
            f_std[f_std == 0] = 1.0
            t_mean, t_std = target.mean(), target.std() or 1.0
            self._scaling = (f_mean, f_std, t_mean, t_std)
            F, target = (F - f_mean) / f_std, (target - t_mean) / t_std

        self.window_ = window
        self.estimator_ = self.make_estimator(params)
        self.estimator_.fit(F, target)

    def predict_range(self, y, start, end, X=None):
        """Prognozy 1-krokowe cen dla dni start..end-1 (dzień t używa tylko danych sprzed t)."""
        y = np.asarray(y, dtype=float)
        F = make_features(log_returns(y), X, np.arange(start, end), self.window_)
        if self._scaling is None:
            r_pred = self.estimator_.predict(F)
        else:
            f_mean, f_std, t_mean, t_std = self._scaling
            r_pred = self.estimator_.predict((F - f_mean) / f_std) * t_std + t_mean
        return y[start - 1:end - 1] * np.exp(np.asarray(r_pred, dtype=float).ravel())

    def fit(self, y_train, y_val, X_train=None, X_val=None):
        """Wybór ustawień na val, potem ponowne uczenie na train+val."""
        y_all = np.r_[y_train, y_val]
        X_all = None if X_train is None else np.vstack([X_train, X_val])
        n_train = len(y_train)

        best_params, best_rmse = self.grid[0], np.inf
        for params in self.grid:
            self._fit_params(y_train, X_train, params)
            pred = self.predict_range(y_all, n_train, len(y_all), X_all)
            rmse = np.sqrt(np.mean((np.asarray(y_val) - pred) ** 2))
            if rmse < best_rmse:
                best_params, best_rmse = params, rmse

        self._fit_params(y_all, X_all, best_params)
        self.params_ = dict(best_params)
        return self

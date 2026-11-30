"""
Model AR(p) / ARX(p) z etapu 2 zapisany w szkielecie etapu 3 (wzór dla nowych modeli).
Daje te same wyniki co LinearAR z src/models/linear_ar.py.
"""

import numpy as np

from src.models.window_model import WindowModel


class OLS:
    """Regresja liniowa ze stałą, metoda najmniejszych kwadratów."""

    def fit(self, F, target):
        design = np.column_stack([np.ones(len(F)), F])
        self.coef_ = np.linalg.lstsq(design, target, rcond=None)[0]
        return self

    def predict(self, F):
        return np.column_stack([np.ones(len(F)), F]) @ self.coef_


class Model(WindowModel):
    name = "AR"
    grid = [{"window": p} for p in (1, 2, 3, 5, 10)]  # window = rząd p

    def make_estimator(self, params):
        return OLS()

    def label(self, has_gt):
        return f"{'ARX' if has_gt else 'AR'}({self.window_})"  # jak w wynikach etapu 2

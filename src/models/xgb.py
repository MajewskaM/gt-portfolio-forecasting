"""Model XGBoost (gradient boosting na drzewach decyzyjnych)."""

from xgboost import XGBRegressor

from src.models.window_model import WindowModel


class Model(WindowModel):
    name = "XGB"
    grid = [{"window": w, "max_depth": d} for w in (1, 2, 3, 5, 10) for d in (2, 3)]

    def make_estimator(self, params):
        return XGBRegressor(n_estimators=100, learning_rate=0.05, random_state=self.seed, **params)
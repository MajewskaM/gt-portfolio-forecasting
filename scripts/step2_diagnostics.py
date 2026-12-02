"""
Uruchomienie:
    python -m scripts.step2_diagnostics
"""

import os
import warnings

import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import adfuller, kpss

from config.portfolio_config import FeatureSet, PortfolioConfig
from src.data.acquisition import DataAcquisition
from src.data.alignment import build_aligned_dataset, scale_gt_train_only
from src.data.portfolio_presets import ROBUSTNESS_PRESETS, get_preset
from src.models.linear_ar import LinearAR, diebold_mariano_test, log_returns
from scripts.step2_autoregressive import fit_predict, make_row

P_GRID = (1, 2, 3, 5, 10)


def rmse(actual, pred):
    return float(np.sqrt(np.mean((actual - pred) ** 2)))


def make_variants(gt, macro_cols, asset_cols):
    return {"baseline": None, "with_gt_macro": gt[macro_cols], "with_gt_asset": gt[asset_cols]}


def load_data(pid):
    """Te same dane i ten sam podział co w step2_autoregressive.py."""
    assets = get_preset(pid)
    cfg_macro = PortfolioConfig(portfolio_id=pid, assets=assets, feature_set=FeatureSet.WITH_GT_MACRO)
    cfg_asset = PortfolioConfig(portfolio_id=pid, assets=assets, feature_set=FeatureSet.WITH_GT_ASSET)
    ohlcv = DataAcquisition(cfg_macro).fetch_ohlcv()
    gt_macro = DataAcquisition(cfg_macro).fetch_gt_for_feature_set()
    gt_asset = DataAcquisition(cfg_asset).fetch_gt_for_feature_set()
    ds = build_aligned_dataset(cfg_asset, ohlcv, {**gt_macro, **gt_asset})
    return ds, list(gt_macro), list(gt_asset), cfg_asset.alpha


def fit_model(y, gt, train_end, val_end):
    """Uczy AR/ARX i zwraca dopasowany model oraz przeskalowane cechy GT."""
    X = scale_gt_train_only(gt, train_end)
    X_tr, X_va = (None, None) if X is None else (X[:train_end], X[train_end:val_end])
    model = LinearAR(p=None).fit(y[:train_end], y[train_end:val_end], X_tr, X_va)
    return model, X


# 1. stabilność modeli AR - pierwiastki wielomianu charakterystycznego

def stability_rows(pid, ds, macro_cols, asset_cols):
    """Największy moduł pierwiastka wielomianu charakterystycznego (< 1 oznacza stabilność)."""
    gt = ds.gt_features
    targets = [(pid, ds.portfolio_value.to_numpy(dtype=float), asset_cols)] + [
        (t, ds.asset_prices[t].to_numpy(dtype=float), [f"Trend_SVI_{t}"])
        for t in ds.asset_prices.columns
    ]
    rows = []
    for name, y, cols in targets:
        for variant, gt_var in make_variants(gt, macro_cols, cols).items():
            model, _ = fit_model(y, gt_var, ds.train_end, ds.val_end)
            phi = model.coef_[1:1 + model.selected_p_]
            max_root = float(np.max(np.abs(np.roots(np.r_[1.0, -phi]))))
            rows.append({
                "portfolio": pid, "series": name, "feature_set": variant,
                "p": model.selected_p_, "max_root_modulus": max_root, "stable": max_root < 1,
            })
    return rows


# 2. prognozy kilkukrokowe - dokładność prognoz na tydzień do przodu (5 sesji), a nie tylko na jeden dzień

def multistep_rows(pid, ds, macro_cols, asset_cols, horizon=5):
    """Prognoza wartości portfela na pełne tygodnie (pon-pt) w zbiorze testowym."""
    y = ds.portfolio_value.to_numpy(dtype=float)
    dates = ds.dates
    starts = [
        t for t in range(ds.val_end, len(y) - horizon + 1)
        if dates[t].dayofweek == 0 and dates[t + horizon - 1].dayofweek == 4
        and (dates[t + horizon - 1] - dates[t]).days == horizon - 1
    ]
    if not starts:
        return []

    actual = np.array([y[t:t + horizon] for t in starts])
    rw = np.array([[y[t - 1]] * horizon for t in starts])
    drift = np.nanmean(log_returns(y[:ds.val_end]))
    forecasts = {
        "naive_rw": rw,
        "rw_drift": np.array([y[t - 1] * np.exp(drift * np.arange(1, horizon + 1)) for t in starts]),
    }
    for name, gt_var in make_variants(ds.gt_features, macro_cols, asset_cols).items():
        model, X = fit_model(y, gt_var, ds.train_end, ds.val_end)
        forecasts[name] = np.array([model.predict_multi_step(y, t - 1, horizon, X) for t in starts])

    rows = []
    for name, pred in forecasts.items():
        for h in range(horizon):
            err = rmse(actual[:, h], pred[:, h])
            p_val = np.nan if name == "naive_rw" else diebold_mariano_test(actual[:, h], rw[:, h], pred[:, h])[1]
            rows.append({
                "portfolio": pid, "model": name, "horizon_sessions": h + 1, "n_weeks": len(starts),
                "RMSE": err, "RMSE_vs_RW": err / rmse(actual[:, h], rw[:, h]), "DM_pvalue_vs_RW": p_val,
            })
    return rows


# 3. stacjonarność i stabilność jakości w czasie - stacjonarność szeregów i stabilność jakości prognoz w czasie
def adf_kpss(x):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return adfuller(x, autolag="AIC")[1], kpss(x, regression="c", nlags="auto")[1]


def stationarity_rows(pid, ds):
    y = ds.portfolio_value.to_numpy(dtype=float)
    r = log_returns(y)[1:]
    series = [
        ("log wartości portfela (poziom), część ucząca", np.log(y[:ds.train_end])),
        ("log-zwroty portfela, część ucząca", r[:ds.train_end - 1]),
        ("log-zwroty portfela, cała próba", r),
    ] + [
        (f"GT ({col}), część ucząca", ds.gt_features[col].iloc[:ds.train_end].to_numpy(dtype=float))
        for col in ds.gt_features.columns
    ]
    rows = []
    for name, x in series:
        adf_p, kpss_p = adf_kpss(x)
        rows.append({
            "portfolio": pid, "series": name, "ADF_pvalue": adf_p, "KPSS_pvalue": kpss_p,
            "ADF_says_stationary": adf_p < 0.05, "KPSS_says_stationary": kpss_p >= 0.05,
        })
    return rows


def returns_by_part_rows(pid, ds):
    r = log_returns(ds.portfolio_value.to_numpy(dtype=float))
    parts = {"ucząca": r[1:ds.train_end], "walidacyjna": r[ds.train_end:ds.val_end], "testowa": r[ds.val_end:]}
    return [
        {"portfolio": pid, "part": name, "mean_daily_return_%": 100 * x.mean(), "std_daily_return_%": 100 * x.std(ddof=1)}
        for name, x in parts.items()
    ]


def quality_over_time_rows(pid, ds, macro_cols, asset_cols, n_parts=3):
    y = ds.portfolio_value.to_numpy(dtype=float)
    test, rw = y[ds.val_end:], y[ds.val_end - 1:-1]
    rows = []
    for name, gt_var in make_variants(ds.gt_features, macro_cols, asset_cols).items():
        pred, _ = fit_predict(y, gt_var, ds.train_end, ds.val_end)
        for i, idx in enumerate(np.array_split(np.arange(len(test)), n_parts), start=1):
            rows.append({
                "portfolio": pid, "feature_set": name, "test_part": i,
                "first_day": ds.dates[ds.val_end + idx[0]].date(),
                "last_day": ds.dates[ds.val_end + idx[-1]].date(),
                "RMSE_vs_RW": rmse(test[idx], pred[idx]) / rmse(test[idx], rw[idx]),
            })
    return rows


# 4. model wielowymiarowy VAR / VARX - zwroty wszystkich aktywów w jednym modelu

def var_design(R, X, days, p):
    days = np.asarray(days)
    blocks = [np.ones((len(days), 1))] + [R[days - k] for k in range(1, p + 1)]
    if X is not None:
        blocks.append(X[days])
    return np.hstack(blocks)


def var_fit(R, X, p, last_day):
    days = np.arange(p + 1, last_day)
    return np.linalg.lstsq(var_design(R, X, days, p), R[days], rcond=None)[0]


def var_predict(prices, R, X, coef, p, days, shares):
    days = np.asarray(list(days))
    r_hat = var_design(R, X, days, p) @ coef
    return (prices[days - 1] * np.exp(r_hat)) @ shares


def var_max_root(coef, p, n_assets):
    size = n_assets * p
    companion = np.zeros((size, size))
    companion[:n_assets, :] = coef[1:1 + size, :].T
    companion[n_assets:, :size - n_assets] = np.eye(size - n_assets)
    return float(np.max(np.abs(np.linalg.eigvals(companion))))


def var_rows(pid, ds, macro_cols, asset_cols, alpha):
    gt = ds.gt_features
    tickers = list(ds.asset_prices.columns)
    prices = ds.asset_prices.to_numpy(dtype=float)
    shares = np.array([ds.shares[t] for t in tickers])
    R = np.vstack([np.full(len(tickers), np.nan), np.diff(np.log(prices), axis=0)])

    y = ds.portfolio_value.to_numpy(dtype=float)
    test, prev = y[ds.val_end:], y[ds.val_end - 1:-1]
    direct_ar, _ = fit_predict(y, None, ds.train_end, ds.val_end)
    info = {"portfolio": pid, "target_mode": "portfolio", "target_name": pid, "aggregation": "multivariate"}

    rows, preds = [], {}
    for name, gt_var in {"var_baseline": None, "varx_macro": gt[macro_cols], "varx_asset": gt[asset_cols]}.items():
        X = scale_gt_train_only(gt_var, ds.train_end)
        best_p = min(
            P_GRID,
            key=lambda p: rmse(y[ds.train_end:ds.val_end], var_predict(prices, R, X, var_fit(R, X, p, ds.train_end), p,range(ds.train_end, ds.val_end), shares)),)
        coef = var_fit(R, X, best_p, ds.val_end)
        preds[name] = var_predict(prices, R, X, coef, best_p, range(ds.val_end, len(y)), shares)

        row = make_row(info, name, f"VAR({best_p})", test, preds[name], prev, direct_ar, prev, alpha)
        row["DM_pvalue_vs_VAR"] = np.nan if name == "var_baseline" else diebold_mariano_test(test, preds["var_baseline"], preds[name])[1]
        row["RMSE_vs_RW"] = row["RMSE"] / rmse(test, prev)
        row["params_per_equation"] = coef.shape[0]
        row["max_root_modulus"] = var_max_root(coef, best_p, len(tickers))
        rows.append(row)
    return rows


def main():
    out_dir = os.path.join("results", "step2_diagnostics")
    os.makedirs(out_dir, exist_ok=True)
    portfolios = ["diversified_9"] + list(ROBUSTNESS_PRESETS)

    tables = {
        k: []
        for k in ["1_stability","2_multistep","3_stationarity","3_returns_by_part","3_quality_over_time","4_var",]
    }
    for pid in portfolios:
        ds, macro_cols, asset_cols, alpha = load_data(pid)
        tables["1_stability"] += stability_rows(pid, ds, macro_cols, asset_cols)
        tables["2_multistep"] += multistep_rows(pid, ds, macro_cols, asset_cols)
        tables["3_stationarity"] += stationarity_rows(pid, ds)
        tables["3_returns_by_part"] += returns_by_part_rows(pid, ds)
        tables["3_quality_over_time"] += quality_over_time_rows(pid, ds, macro_cols, asset_cols)
        tables["4_var"] += var_rows(pid, ds, macro_cols, asset_cols, alpha)

    for name, rows in tables.items():
        table = pd.DataFrame(rows)
        table.round(4).to_csv(os.path.join(out_dir, f"{name}.csv"), index=False)
        print(f"\n=== {name} ===")
        if name == "1_stability":
            summary = table.groupby("portfolio").agg(models=("stable", "size"),unstable=("stable", lambda s: int((~s).sum())),max_root_modulus=("max_root_modulus", "max"),)
            print(summary.round(4).to_string())
        else:
            print(table.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
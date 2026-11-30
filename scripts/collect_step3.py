"""
Etap 3: łączy wyniki wszystkich modeli (results/step3/<model>/) z wynikami AR z etapu 2 (results/step2/)
i porównuje każdy model z AR dla tego samego celu i wariantu GT (RMSE_vs_AR, test DM).

    python -m scripts.collect_step3
"""

import glob
import os

import numpy as np
import pandas as pd

from src.models.linear_ar import diebold_mariano_test

STEP2_DIR = os.path.join("results", "step2")
STEP3_DIR = os.path.join("results", "step3")
KEYS = ["portfolio", "target_mode", "target_name", "aggregation", "feature_set"]


def prediction_file(run_dir, row):
    """Plik z prognozami dla wiersza tabeli wyników (nazwy jak w run_model.py)."""
    pid, fs = row["portfolio"], row["feature_set"]
    if row["aggregation"] == "direct":
        name = f"pred_{pid}_portfolio_direct_{fs}.csv"
    elif row["aggregation"] == "bottom_up":
        name = f"pred_{pid}_portfolio_bottomup_{fs}.csv"
    else:
        name = f"pred_{pid}_single_{row['target_name']}_{fs}.csv"
    return os.path.join(run_dir, name)


def load_results():
    step2_file = os.path.join(STEP2_DIR, "step2_metrics_summary.csv")
    if not os.path.exists(step2_file):
        raise SystemExit("Brak results/step2 - najpierw: python -m scripts.step2_autoregressive --all-presets")
    ar = pd.read_csv(step2_file)
    ar.insert(0, "model", "ar")
    ar["run_dir"] = STEP2_DIR
    tables = [ar]

    for summary_file in sorted(glob.glob(os.path.join(STEP3_DIR, "*", "metrics_summary.csv"))):
        run_dir = os.path.dirname(summary_file)
        if os.path.basename(run_dir) == "ar":
            continue  # AR jest już wczytany z etapu 2 (te same wyniki)
        table = pd.read_csv(summary_file)
        table.insert(0, "model", os.path.basename(run_dir))
        table["run_dir"] = run_dir
        tables.append(table)
    return pd.concat(tables, ignore_index=True)


def compare_with_ar(results):
    ar = results[results["model"] == "ar"].set_index(KEYS)
    rows = []
    for _, row in results.iterrows():
        row = row.copy()
        row["RMSE_vs_AR"], row["DM_stat_vs_AR"], row["DM_pvalue_vs_AR"] = np.nan, np.nan, np.nan
        key = tuple(row[k] for k in KEYS)
        if row["model"] != "ar" and row["feature_set"] != "naive_rw" and key in ar.index:
            ar_row = ar.loc[key]
            row["RMSE_vs_AR"] = row["RMSE"] / ar_row["RMSE"]
            own = pd.read_csv(prediction_file(row["run_dir"], row))
            ar_pred = pd.read_csv(prediction_file(ar_row["run_dir"], row))
            if not own["Date"].astype(str).equals(ar_pred["Date"].astype(str)):
                raise SystemExit(f"Różne dni testowe dla {key} - nie można porównać z AR")
            row["DM_stat_vs_AR"], row["DM_pvalue_vs_AR"] = diebold_mariano_test(
                own["Actual"].to_numpy(), ar_pred["Predicted"].to_numpy(), own["Predicted"].to_numpy())
        rows.append(row)
    return pd.DataFrame(rows).drop(columns="run_dir")


def main():
    results = compare_with_ar(load_results())
    os.makedirs(STEP3_DIR, exist_ok=True)
    out_file = os.path.join(STEP3_DIR, "all_models.csv")
    results.round(4).to_csv(out_file, index=False)

    direct = results[(results["aggregation"] == "direct") & (results["feature_set"] != "naive_rw")]
    print("\nRMSE względem modelu naiwnego (portfel, prognoza bezpośrednia):")
    print(direct.pivot_table(index=["portfolio", "feature_set"], columns="model", values="RMSE_vs_RW").round(4))
    print(f"\nZapisano: {out_file}")


if __name__ == "__main__":
    main()

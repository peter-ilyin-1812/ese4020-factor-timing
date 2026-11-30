# ese 4020 - recompute results.json from val_predictions.csv, no refit.
# Use when: you want extra block lengths, crisis subsets, cost intervals, or per-portfolio R2_OS
# on predictions already produced by experiments.py. Does NOT add new models or universes.
#
# usage:
#   python analyze.py results_all results_pit
import argparse, json, os
import pandas as pd

from analysis import compute_results

ap = argparse.ArgumentParser()
ap.add_argument("dirs", nargs="+")
args = ap.parse_args()

MODEL_ORDER = ["hm", "ols", "ridge", "lasso", "enet"]

for d in args.dirs:
    d = d.rstrip("/")
    preds_path = os.path.join(d, "val_predictions.csv")
    if not os.path.exists(preds_path):
        print(f"skip {d}: no val_predictions.csv"); continue
    preds = pd.read_csv(preds_path)
    models = [m for m in MODEL_ORDER if m in preds.columns]
    old = {}
    results_path = os.path.join(d, "results.json")
    if os.path.exists(results_path):
        old = json.load(open(results_path))
    # keep run-level metadata (pit, final, eval_window, panel) from the previous results.json
    meta = {k: old.get(k) for k in ("panel", "pit", "pit_mode", "final", "eval_window",
                                    "n_inputs_max", "test_period_loaded") if k in old}
    res = compute_results(preds, models, meta=meta)
    json.dump(res, open(results_path, "w"), indent=1, default=float)
    print(f"{d}: models={models}, n_signals={res['n_signals']}, "
          f"val_months={res['val_months']}, val_forecasts={res['val_forecasts']}")

# ese 4020 - experiments after the baseline checkpoint
# hist. mean, OLS (own-portfolio lag1 + mom12), ridge (course baseline), lasso, elastic net.
# same split, folds, gap and bootstrap as baseline.py.
# 2010-2024 is dropped at load time unless --final is set (frozen-spec evaluation).
#
# usage:
#   python experiments.py --data data/ --out results_5/                                   # the 5 baseline signals
#   python experiments.py --data PredictorLSretWide.parquet --out results_all/            # every signal observed 1972-2009
#   python experiments.py --data PredictorLSretWide.parquet --doc SignalDoc.csv --pit --out results_pit/
#       --pit: at each scored year Y, only signals published before Y are targets. --pit_mode both (default)
#              also restricts inputs; --pit_mode targets keeps all inputs (diagnostic, not investable).
#   python experiments.py --data PredictorLSretWide.parquet --final --out results_final/  # 2010-2024 eval, only after freeze
import argparse, glob, json, os, pickle, time
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.linear_model import enet_path

from analysis import compute_results

seed = 4020
nlags, gap, K = 12, 12, 5
minStocks = 100
valStart, valEnd, testStart, testEnd = "1990-01", "2009-12", "2010-01", "2024-12"
ridgeGrid = np.logspace(0, 8, 33)          # baseline used 1e0..1e6; widened because inputs go from 60 to ~1,800
enetGrid = np.logspace(1, -2, 13)          # descending, in % return units; top of grid zeroes every coefficient
l1s = {"lasso": 1.0, "enet": 0.5}


def load(path, start, final=False):
    if os.path.isdir(path):                # baseline csv format (has leg counts -> thin-month filter)
        df = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(path + "/*.csv"))])
        df["ym"] = pd.to_datetime(df.date).dt.to_period("M")
        R = df.pivot(index="ym", columns="signalname", values="ret").sort_index()
        bad = df[(df.Nlong < minStocks) | (df.Nshort < minStocks)].ym
        R = R[~R.index.isin(bad)].dropna()
    else:
        R = pd.read_parquet(path)
        R.index = pd.to_datetime(R.pop("date")).dt.to_period("M")
        R = R.sort_index().loc[start:]
        # universe is always chosen on pre-2010 data so --final does not change which signals enter
        pre = R[R.index < pd.Period(testStart)]
        R = R.loc[:, pre.notna().all()]
    if not final:
        R = R[R.index < pd.Period(testStart)]
    return R


def scale(a, b):
    mu, sd = a.mean(0), a.std(0, ddof=0)
    sd[sd == 0] = 1
    return (a - mu) / sd, (b - mu) / sd


def ridge_preds(xtr, ytr, xva, grid):
    # all penalties at once from one svd; same solution as sklearn Ridge with intercept
    ym = ytr.mean(0)
    U, s, Vt = np.linalg.svd(xtr, full_matrices=False)
    Uy = U.T @ (ytr - ym)
    xv = xva @ Vt.T
    return [ym + xv @ ((s / (s**2 + a))[:, None] * Uy) for a in grid]


def enet_one(xtr, G, y, xvas, l1, grid):
    ym = y.mean()
    _, coefs, _ = enet_path(xtr, y - ym, l1_ratio=l1, alphas=grid, precompute=G, Xy=xtr.T @ (y - ym),
                            max_iter=3000, tol=1e-3)
    return [ym + xv @ coefs for xv in xvas], (coefs != 0).sum(0)


def enet_preds(xtr, ytr, xva, l1, grid, jobs):
    G = xtr.T @ xtr
    out = Parallel(n_jobs=jobs)(delayed(enet_one)(xtr, G, ytr[:, j], [xva], l1, grid) for j in range(ytr.shape[1]))
    P = np.stack([o[0][0] for o in out], axis=2)          # rows x alphas x targets
    nz = np.stack([o[1] for o in out], axis=1)            # alphas x targets
    return [P[:, i, :] for i in range(len(grid))], nz


def fit_predict(model, xtr, ytr, xva, grid, jobs):
    if model == "ridge":
        return ridge_preds(xtr, ytr, xva, grid), None
    return enet_preds(xtr, ytr, xva, l1s[model], grid, jobs)


def pick(model, X, Y, grid, jobs):
    # blocked k-fold: contiguous folds, gap months purged on both sides, scaling fit on training folds
    n = len(X)
    err = np.zeros(len(grid))
    e = np.linspace(0, n, K + 1).astype(int)
    for k in range(K):
        va = np.arange(e[k], e[k + 1])
        tr = np.r_[np.arange(0, max(e[k] - gap, 0)), np.arange(min(e[k + 1] + gap, n), n)]
        xtr, xva = scale(X[tr], X[va])
        P, _ = fit_predict(model, xtr, Y[tr], xva, grid, jobs)
        err += [((Y[va] - p)**2).sum() for p in P]
    return int(err.argmin())


def ols_predict(ztr, ytr, zva):
    """Closed-form OLS with intercept via lstsq. ytr may be 1-D (per-portfolio target)."""
    A = np.c_[np.ones(len(ztr)), ztr]
    Av = np.c_[np.ones(len(zva)), zva]
    b, *_ = np.linalg.lstsq(A, ytr, rcond=None)
    return Av @ b


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/")
    ap.add_argument("--out", default="results_5/")
    ap.add_argument("--start", default="1972-01")
    ap.add_argument("--doc", default=None)
    ap.add_argument("--pit", action="store_true")
    ap.add_argument("--pit_mode", choices=["both", "targets"], default="both",
                    help="both: restrict inputs and targets by publication year (investable). "
                         "targets: restrict only targets (diagnostic, not investable).")
    ap.add_argument("--final", action="store_true",
                    help="evaluate on 2010-2024 instead of 1990-2009. Use ONLY after the spec is frozen.")
    ap.add_argument("--models", default="hm,ols,ridge,lasso,enet")
    ap.add_argument("--jobs", type=int, default=-1)
    ap.add_argument("--budget", type=float, default=1e9, help="stop after this many seconds; rerun to resume")
    args = ap.parse_args()
    if args.final:
        print(f"WARNING: --final set. Evaluating on {testStart}..{testEnd}. "
              f"This should only be run with the frozen specification.")
    os.makedirs(args.out, exist_ok=True)
    models = args.models.split(",")
    assert models[0] == "hm", "hm must be first in --models"
    fitted = [m for m in models if m != "hm"]

    R = load(args.data, args.start, final=args.final)
    pub = None
    if args.pit:
        doc = pd.read_csv(args.doc).set_index("Acronym")
        pub = doc.Year.reindex(R.columns)
        R = R.loc[:, pub.notna()]
        pub = pub[R.columns]
    ports = list(R.columns)

    X = pd.concat({l: R.shift(l) for l in range(1, nlags + 1)}, axis=1)
    X.columns = [f"{s}_{l}" for l, s in X.columns]
    keep = X.notna().all(axis=1)
    X, Y = X[keep], R[keep]
    # own-portfolio OLS features: lag1 and 12-month mean ending at t-1
    R_lag1 = R.shift(1).loc[Y.index]
    R_mom12 = R.shift(1).rolling(12).mean().loc[Y.index]

    vStart, vEnd = (testStart, testEnd) if args.final else (valStart, valEnd)
    vm = Y.index[(Y.index >= pd.Period(vStart)) & (Y.index <= pd.Period(vEnd))]
    assert len(vm), f"no evaluation months in {vStart}..{vEnd}"
    if not args.final:
        assert vm.max() < pd.Period(testStart) and R.index.max() < pd.Period(testStart)

    ck = args.out + "/checkpoints/"
    os.makedirs(ck, exist_ok=True)
    rows, chosen = [], []
    t0 = time.time()
    for yr in sorted(set(vm.year)):
        if os.path.exists(ck + f"{yr}.pkl"):        # resume: refits are deterministic, so reuse finished years
            r_, c_ = pickle.load(open(ck + f"{yr}.pkl", "rb"))
            rows += r_; chosen.append(c_)
            continue
        if time.time() - t0 > args.budget:
            print("budget reached, rerun to continue"); raise SystemExit(3)
        nrow = len(rows)
        mths = vm[vm.year == yr]
        trainEnd = mths.min() - gap - 1
        tr = Y.index <= trainEnd
        # targets: all ports, or pub-filtered.
        tgt = ports if pub is None else [p for p in ports if pub[p] < yr]
        # inputs: pub-filtered for pit_mode=both; all ports for pit_mode=targets.
        inp = tgt if (pub is None or args.pit_mode == "both") else ports
        xcols = [c for c in X.columns if c.rsplit("_", 1)[0] in inp]
        Xtr, Ytr = X.loc[tr, xcols].values, Y.loc[tr, tgt].values
        xs, xt = scale(Xtr, X.loc[mths, xcols].values)
        P = {"hm": np.tile(Ytr.mean(0), (len(mths), 1))}
        rec = {"year": yr, "n_train_months": int(tr.sum()), "n_ports": len(tgt),
               "n_inputs_shared": len(xcols)}

        if "ols" in fitted:
            pOLS = np.zeros((len(mths), len(tgt)))
            for j, p in enumerate(tgt):
                ztr = np.c_[R_lag1.loc[Y.index[tr], p].values, R_mom12.loc[Y.index[tr], p].values]
                zva = np.c_[R_lag1.loc[mths, p].values, R_mom12.loc[mths, p].values]
                pOLS[:, j] = ols_predict(ztr, Ytr[:, j], zva)
            P["ols"] = pOLS

        for m in fitted:
            if m == "ols":
                continue
            grid = ridgeGrid if m == "ridge" else enetGrid
            i = pick(m, Xtr, Ytr, grid, args.jobs)
            Pm, nz = fit_predict(m, xs, Ytr, xt, grid, args.jobs)
            P[m] = Pm[i]
            rec[m + "_alpha"] = float(grid[i])
            rec[m + "_grid_edge"] = bool(i in (0, len(grid) - 1))
            if nz is not None:
                rec[m + "_mean_nonzero"] = float(nz[i].mean())
        chosen.append(rec)
        for i, t in enumerate(mths):
            for j, p in enumerate(tgt):
                rows.append((str(t), p, Y.loc[t, p], *[P[m][i, j] for m in models]))
        pickle.dump((rows[nrow:], rec), open(ck + f"{yr}.pkl", "wb"))
        print(yr, rec, f"{time.time() - t0:.0f}s", flush=True)

    preds = pd.DataFrame(rows, columns=["month", "port", "r", *models])
    chosen = pd.DataFrame(chosen)
    preds.to_csv(args.out + "/val_predictions.csv", index=False)
    chosen.to_csv(args.out + "/chosen.csv", index=False)

    meta = {"panel": [str(R.index.min()), str(R.index.max()), len(R)],
            "pit": args.pit, "pit_mode": args.pit_mode if args.pit else None,
            "final": args.final, "eval_window": [vStart, vEnd],
            "n_inputs_max": X.shape[1], "test_period_loaded": bool(args.final)}
    res = compute_results(preds, models, meta=meta)
    json.dump(res, open(args.out + "/results.json", "w"), indent=1, default=float)
    # print a trimmed view so the console does not get buried in per-portfolio R2
    short = {k: v for k, v in res.items() if k != "per_portfolio_r2"}
    short["per_portfolio_r2_count"] = len(res.get("per_portfolio_r2", {}))
    print(json.dumps(short, indent=1, default=float))

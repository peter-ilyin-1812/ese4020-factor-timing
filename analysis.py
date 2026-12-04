# ese 4020 - shared metrics and bootstrap for experiments.py and analyze.py
# all CIs use the same seed per block length, so metrics at a given block length
# are evaluated on the same resampled months (paired across metrics).
import numpy as np
import pandas as pd

seed = 4020
nboot = 2000
blks = [6, 12, 24]
costs = [0.10, 0.25, 0.50]
primary_blk = 12

# year-based masks on the validation window. "ex_both" is the main-text robustness.
crisis = {
    "full":       lambda yr: np.ones_like(yr, dtype=bool),
    "ex_2000_03": lambda yr: ~np.isin(yr, [2000, 2001, 2002, 2003]),
    "ex_2009":    lambda yr: yr != 2009,
    "ex_both":    lambda yr: ~np.isin(yr, [2000, 2001, 2002, 2003, 2009]),
}


def pivot_preds(preds, models):
    return {c: preds.pivot(index="month", columns="port", values=c).values
            for c in ["r", *models]}


def month_years(preds):
    months = sorted(preds["month"].unique())
    return np.array([pd.Period(m, "M").year for m in months])


def r2(d, m, mask=None):
    ok = ~np.isnan(d["r"])
    if mask is not None:
        ok = ok & mask[:, None]
    return 1 - ((d["r"] - d[m])[ok]**2).sum() / ((d["r"] - d["hm"])[ok]**2).sum()


def strat(d, m):
    return np.nanmean(np.sign(d[m]) * d["r"], axis=1)


def turnover(d, m):
    w = np.sign(d[m]) / np.sum(~np.isnan(d["r"]), axis=1, keepdims=True)
    w = np.nan_to_num(w)
    return np.r_[0, np.abs(np.diff(w, axis=0)).sum(1)]


def sr(d, m, c=0.0):
    s = strat(d, m)
    if c:
        s = s - 2 * c * turnover(d, m)
    return np.sqrt(12) * s.mean() / s.std(ddof=1)


def block_indices(T, blk, rng):
    st = rng.integers(0, T, size=int(np.ceil(T / blk)))
    return np.concatenate([(s + np.arange(blk)) % T for s in st])[:T]


def ci(D, fn, blk, s=seed, n=nboot):
    """Point estimate + percentile CI via circular block bootstrap."""
    T = D["r"].shape[0]
    rng = np.random.default_rng(s)
    out = np.empty(n)
    for b in range(n):
        idx = block_indices(T, blk, rng)
        out[b] = fn({k: v[idx] for k, v in D.items()})
    return [fn(D), *np.percentile(out, [2.5, 97.5])]


def per_port_r2(preds, fitted, blk=primary_blk):
    """Per-portfolio R2_OS with CI. Each portfolio is bootstrapped on its own months
    (nan rows dropped for that portfolio)."""
    out = {}
    for p, sub in preds.groupby("port", sort=True):
        sub = sub.sort_values("month")
        d = {c: sub[c].values.reshape(-1, 1) for c in ["r", "hm", *fitted]}
        ok = ~np.isnan(d["r"][:, 0])
        d = {k: v[ok] for k, v in d.items()}
        if len(d["r"]) < 24:
            continue
        out[p] = {m: ci(d, lambda x, m=m: r2(x, m), blk) for m in fitted}
    return out


def compute_results(preds, models, meta=None):
    """Compute all reported metrics with bootstrap CIs.

    preds: dataframe with columns month, port, r, and one column per model in `models`
           (models always includes 'hm'). Month is a string YYYY-MM.
    models: list of model names present in preds, with 'hm' first.
    meta:   dict passed through to the output (universe size, pit, chosen alphas, etc.)
    """
    assert models[0] == "hm"
    fitted = [m for m in models if m != "hm"]
    D = pivot_preds(preds, models)
    yr = month_years(preds)

    res = dict(meta or {})
    res.update(models=models, blks=blks, costs=costs, primary_blk=primary_blk,
               val_months=int(preds["month"].nunique()),
               val_forecasts=int(len(preds)),
               n_signals=int(preds["port"].nunique()))

    # R2_OS: four crisis variants x three block lengths, for each fitted model.
    # The paper uses the full-window, blk=12 value as the primary and ex_both as the
    # main-text robustness; the other 10 variants per model are appendix material.
    #
    # Year array is included in D so that after bootstrap resampling (which shuffles
    # row order), each draw recomputes the crisis mask from its own resampled years,
    # keeping the CI consistent with the point estimate.
    D_yr = {**D, "_yr": yr}
    r2_block = {}
    for variant, fn in crisis.items():
        mask = fn(yr)
        res[f"n_months_{variant}"] = int(mask.sum())
        for m in fitted:
            for blk in blks:
                key = (m, variant, blk)
                r2_block[key] = ci(D_yr, lambda d, m=m, cfn=fn: r2(d, m, cfn(d["_yr"])), blk)
        # flat keys the paper reads directly (12-month blocks)
        for m in fitted:
            res[f"r2os_{m}_{variant}"] = r2_block[(m, variant, primary_blk)]
    # back-compat: r2os_<m> == full window, primary block length
    for m in fitted:
        res[f"r2os_{m}"] = r2_block[(m, "full", primary_blk)]
        for blk in blks:
            if blk == primary_blk:
                continue
            res[f"r2os_{m}_blk{blk}"] = r2_block[(m, "full", blk)]

    # Sharpe (gross) and paired difference vs HM, each block length.
    for m in models:
        res[f"sharpe_{m}"] = ci(D, lambda d, m=m: sr(d, m), primary_blk)
        for blk in blks:
            if blk == primary_blk:
                continue
            res[f"sharpe_{m}_blk{blk}"] = ci(D, lambda d, m=m: sr(d, m), blk)
    for m in fitted:
        res[f"sharpe_{m}_minus_hm"] = ci(D, lambda d, m=m: sr(d, m) - sr(d, "hm"), primary_blk)
        for blk in blks:
            if blk == primary_blk:
                continue
            res[f"sharpe_{m}_minus_hm_blk{blk}"] = ci(D, lambda d, m=m: sr(d, m) - sr(d, "hm"), blk)

    # Turnover (deterministic, no CI).
    for m in models:
        res[f"turnover_{m}"] = float(turnover(D, m).mean())

    # Net Sharpe at each cost: point estimate, model CI, and paired difference vs HM net.
    for c in costs:
        res[f"sharpe_net_hm_c{c}"] = ci(D, lambda d, c=c: sr(d, "hm", c), primary_blk)
        for m in fitted:
            res[f"sharpe_net_{m}_c{c}"] = ci(D, lambda d, m=m, c=c: sr(d, m, c), primary_blk)
            res[f"sharpe_net_{m}_minus_hm_c{c}"] = ci(
                D, lambda d, m=m, c=c: sr(d, m, c) - sr(d, "hm", c), primary_blk)

    # Break-even cost where model net Sharpe ties HM net.
    cs = np.linspace(0, 2, 2001)
    for m in fitted:
        gapc = np.array([sr(D, m, c) - sr(D, "hm", c) for c in cs])
        res[f"breakeven_cost_{m}"] = float(cs[np.argmax(gapc <= 0)]) if (gapc <= 0).any() else None
        res[f"forecast_sd_{m}"] = float(preds.groupby("port")[m].std().mean())
    res["forecast_sd_hm"] = float(preds.groupby("port")["hm"].std().mean())

    # Per-portfolio R2_OS at the primary block length (appendix table / Analysis section).
    res["per_portfolio_r2"] = per_port_r2(preds, fitted, blk=primary_blk)

    return res

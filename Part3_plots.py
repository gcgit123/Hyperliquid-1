"""

Part 3: the real residual (PCA hedge on the HL perps), and how it behaves out of hours

"""


import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from paths import DATA_PATH
PATH_TO_DATA = DATA_PATH
KR = {"SMSN", "SKHX"}


# Days removed from every analysis. 25 May 2026 (US holiday): DRAM's quote was pinned at one price with a huge bid wall
# (no market buys allowed until the external oracle updated, limits could not go higher): not a real price or real liquidity.
# Frozen-quote days: more than half of an asset's 1-minute rows have an unchanged bid and ask (DRAM 4 May; SKHX and SMSN 9-10 May and 6 Jun;
# MU 10 Oct). A stale quote is not a price anyone could trade at, so the day is removed for every asset, the same way as 25 May.
EXCLUDE_DAYS = pd.to_datetime(["2026-05-04", "2026-05-09", "2026-05-10", "2026-05-25", "2026-06-06", "2026-10-10"])


def load() -> pd.DataFrame:
    all_data = pd.read_parquet(path = PATH_TO_DATA)
    all_data["ts"] = pd.to_datetime(all_data["ts"], unit="s")
    all_data = all_data.set_index("ts").sort_index()
    return all_data[~all_data.index.normalize().isin(EXCLUDE_DAYS)]


CLEAN_DATA = load()
MIDS = CLEAN_DATA.assign(mid=(CLEAN_DATA.ask + CLEAN_DATA.bid) / 2).pivot(columns="asset", values="mid")

# Target -> its peers (the target is added by build_residual)
UNIVERSE = {"EWY": ['SKHX','SMSN'],
            "DRAM": ['MU','SKHX','SNDK','SMSN']}
FIT_BARS = 768      # 15-min bars the PCA is fitted on
REFIT_BARS = 24     # weights are held fixed for this many bars, then refitted on the window just before
MA_BARS = 48        # rolling mean window for the residual level = 12h
PRE_WIN, POST_WIN = 360, 30      # minutes either side of the anchor: the run-up matters, once the external feed is tracked the rest does not
ANCHOR_SHIFT = pd.Timedelta(minutes=-55)     # anchor = first external-tracked price: 55 min before the Monday cash open (the jump lands in the first minutes of that hour)

# Days with no cash open (typed by hand).
NYSE_HOLIDAYS = pd.to_datetime(["2026-05-25", "2026-06-19", "2026-07-03", "2026-09-07"])
KRX_HOLIDAYS = pd.to_datetime(["2026-05-25", "2026-06-03", "2026-08-17", "2026-09-24", "2026-09-25",
                               "2026-10-05", "2026-10-09"])
FIRST_DAY, LAST_DAY = "2026-05-14", "2026-11-19"     # first day the residual (and its 12h mean) exists, last day of the data


def fit_weights(window: pd.DataFrame, target: str) -> tuple[pd.Series, float]:
    sd = window.std()
    z = (window - window.mean()) / sd
    e_val, e_vec = np.linalg.eigh(np.corrcoef(z.values, rowvar=False))
    v = pd.Series(e_vec[:, -1], index=window.columns)      # eigh sorts ascending, so the last one is PC1
    if v.mean() < 0:
        v = -v
    vt = v[target]
    # per $1 of target: hedge = - v_t * v_j * (sd_t / sd_j) / (1 - v_t^2) in each peer j
    w = (-vt * v * (sd[target] / sd) / (1 - vt**2)).drop(target)
    return w, e_val[-1] / e_val.sum()


def get_mids(assets: list[str], freq: str) -> pd.DataFrame:
    mids = MIDS[assets].resample(freq).last().dropna()
    for day in EXCLUDE_DAYS:                                           # no return may span a removed day: blank the first bar after it
        after = mids.index[mids.index >= day + pd.Timedelta(days=1)]   # (its return and the next one become NaN and are dropped by the callers)
        if len(after):
            mids.loc[after[0]] = np.nan
    return mids


def build_residual(target: str, rets: pd.DataFrame | None = None) -> tuple[pd.Series, pd.DataFrame, list]:
    """Out-of-sample hedged return of 1 long target + its hedge (15-min bars), the weights used, PC1 share per fit.
    rets: 15-min log returns of target + peers; left out, they are built from the data (Part 4's placebo passes scrambled ones)."""
    assets = [target] + [a for a in UNIVERSE[target] if a != target]    # UNIVERSE lists the peers; the target goes first
    if rets is None:
        rets = np.log(get_mids(assets, "15min")).diff().dropna()

    hedged, weights, pc1 = [], [], []
    for i in range(FIT_BARS, len(rets), REFIT_BARS):
        w, share = fit_weights(rets.iloc[i - FIT_BARS:i], target)       # fitted on the past only
        block = rets.iloc[i:i + REFIT_BARS]                             # applied to the next bars
        hedged.append(block[target] + block[w.index] @ w)               # return of long target + hedge = residual return
        weights.append(pd.DataFrame([w] * len(block), index=block.index))
        pc1.append(share)
    return pd.concat(hedged), pd.concat(weights), pc1


def fine_residual(target: str, weights: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """Same residual on 1-min bars, using the 15-min weights that were in force. Returns (1-min hedged return in bp, deviation from the 12h mean in bp)."""
    peers = list(weights.columns)
    rets = np.log(get_mids([target] + peers, "1min")).diff().dropna()
    w = weights.reindex(rets.index, method="ffill").dropna()
    hedged = rets.loc[w.index, target] + (rets.loc[w.index, peers] * w).sum(axis=1)
    level = hedged.cumsum()
    dev = (level - level.rolling(f"{MA_BARS * 15}min").mean()) * 1e4
    return hedged * 1e4, dev.loc[level.index[0] + pd.Timedelta(minutes=MA_BARS * 15):]    # drop the warm-up of the mean


def cash_opens(venue: str) -> pd.DataFrame:
    """One row per cash session: open and close in naive UTC, and whether it is a Monday (the one after a weekend)."""
    days = pd.bdate_range(FIRST_DAY, LAST_DAY)
    if venue == "KR":
        days = days.difference(KRX_HOLIDAYS)
        opens, closes = days, days + pd.Timedelta(hours=6, minutes=30)      # 09:00-15:30 KST = 00:00-06:30 UTC, no DST
    else:
        days = days.difference(NYSE_HOLIDAYS)
        to_utc = lambda h, m: (days + pd.Timedelta(hours=h, minutes=m)).tz_localize("America/New_York").tz_convert("UTC").tz_localize(None)
        opens, closes = to_utc(9, 30), to_utc(16, 0)                        # 09:30-16:00 ET, DST handled by the tz
    return pd.DataFrame({"open": opens, "close": closes, "monday": days.weekday == 0})


def real_residuals(target: str = "DRAM", as_png: bool = False):
    print("The assets used:\n" + "\n".join(f"-{a}" for a in [target] + UNIVERSE[target]))
    hedged, weights, pc1 = build_residual(target)

    level = hedged.cumsum()                      # residual "price"
    mean = level.rolling(MA_BARS).mean()
    resid = (level - mean) * 1e4                 # in bp

    fig, axes = plt.subplots(3, 1, figsize=(12, 10), sharex=True, layout="constrained")

    axes[0].plot(level.index, level.values, color="blue", label=f"{target} residual (cumulative)")
    axes[0].plot(mean.index, mean.values, color="orange", label=f"{MA_BARS}-bar rolling mean")
    axes[0].set_ylabel("cumulative residual (log return)")
    axes[0].legend()

    axes[1].plot(resid.index, resid.values, color="blue")
    axes[1].axhline(0, color="grey", lw=0.8)
    axes[1].set_ylabel("residual - rolling mean (bp)")

    for a in weights.columns:
        axes[2].plot(weights.index, weights[a].values, label=a)
    axes[2].set_ylabel(f"hedge weight (USD per 1 USD {target})")
    axes[2].legend(ncol=len(weights.columns))
    axes[2].tick_params(axis="x", labelrotation=30)

    fig.suptitle(f"{target} vs peers: PCA residual (PC1 explains {np.mean(pc1):.0%} of variance on average)")

    if as_png:
        plt.savefig(f"images/Part3_residuals_{target}.png", dpi=200)
        plt.close(fig)
    else:
        plt.show()


def residual_histogram(target: str = "DRAM", as_png: bool = False):
    hedged, _, _ = build_residual(target)
    level = hedged.cumsum()
    resid = ((level - level.rolling(MA_BARS).mean()) * 1e4).dropna()      # residual - rolling mean, bp
    third = len(resid) // 3
    early, late = resid.iloc[:third], resid.iloc[-third:]                 # first and last third of the data, same number of bars

    lim = np.percentile(np.abs(resid), 99.5)
    bins = np.linspace(-lim, lim, 81)                                     # shared bins, so the widths are comparable

    fig, ax = plt.subplots(figsize=(12, 5), layout="constrained")
    ax.hist(early, bins=bins, color="red", alpha=0.45,
            label=f"early: {early.index[0]:%d %b} to {early.index[-1]:%d %b} (sd {early.std():.0f} bp)")
    ax.hist(late, bins=bins, color="blue", alpha=0.45,
            label=f"late: {late.index[0]:%d %b} to {late.index[-1]:%d %b} (sd {late.std():.0f} bp)")
    ax.axvline(0, color="grey", lw=0.8)
    ax.set_xlabel("residual - rolling mean (bp)")
    ax.set_ylabel("number of 15-min bars")
    ax.set_title(f"{target}: distribution of the residual around its mean, early vs late")
    ax.legend()

    if as_png:
        plt.savefig(f"images/Part3_hist_{target}.png", dpi=200)
        plt.close(fig)
    else:
        plt.show()


def hero_ratio(target: str = "DRAM", as_png: bool = False):
    """Hedged (residual) vol over the target's own vol, by month: the hero chart. Plain out-of-sample PCA hedge, no strategy."""
    hedged, _, _ = build_residual(target)
    own = np.log(get_mids([target], "15min")).diff().dropna()[target].reindex(hedged.index)
    d = pd.DataFrame({"resid": hedged, "target": own}).dropna()

    def vol(x):                                                            # bp per sqrt-hour from 15-min returns
        return np.sqrt((x ** 2).mean() * 4) * 1e4

    month = d.groupby(d.index.to_period("M")).agg(vol)
    week = d.groupby(d.index.to_period("W")).agg(vol)
    month.index, week.index = month.index.to_timestamp() + pd.Timedelta(days=14), week.index.to_timestamp() + pd.Timedelta(days=3)
    week = week.iloc[1:-1]                                                 # drop the partial first and last week

    fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True, layout="constrained")
    ax = axes[0]
    ax.plot(week.index, week.resid / week.target, color="grey", lw=0.8, alpha=0.6, label="weekly")
    ax.plot(month.index, month.resid / month.target, color="black", lw=2, marker="o", label="monthly")
    for t, r in (month.resid / month.target).items():
        ax.annotate(f"{r:.2f}", (t, r), textcoords="offset points", xytext=(0, 8), ha="center")
    ax.axhline(1, color="grey", lw=0.8, ls="--")                           # 1 = the hedge removes nothing
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("hedged vol / target vol")
    ax.set_title(f"{target}: how much of its own volatility survives the hedge (1 = none removed)")
    ax.legend()

    ax = axes[1]
    ax.plot(month.index, month.target, color="blue", lw=2, marker="o", label=f"{target} on its own")
    ax.plot(month.index, month.resid, color="red", lw=2, marker="o", label="after the hedge (residual)")
    ax.set_ylabel("volatility (bp per sqrt-hour)")
    ax.set_title("both vols, so a quieter or noisier market cannot fake the fall")
    ax.legend()

    if as_png:
        plt.savefig(f"images/Part3_hero_{target}.png", dpi=200)
        plt.close(fig)
    else:
        plt.show()


def reopen_profile(target: str = "DRAM", as_png: bool = False):
    """Average |move| away from the price at the first Korean cash open of the week, minute by minute either side, early / late (the first and last 12 opens)."""
    assets = ["SKHX", "SMSN", "MU", "SNDK"]
    stages = ["early", "late"]
    colors = ["red", "blue"]
    grid = np.arange(-PRE_WIN, POST_WIN + 1, 5)                                # minutes from the anchor, 5-min steps
    offsets = pd.to_timedelta(grid, unit="min")
    mondays = cash_opens("KR").query("monday").open + ANCHOR_SHIFT              # first external price of a true Monday: holiday Mondays are already gone

    _, weights, _ = build_residual(target)
    ret_1m, _ = fine_residual(target, weights)
    series = {a: np.log(MIDS[a].dropna()) * 1e4 for a in assets}                # price as log, in bp
    series[f"{target} residual"] = ret_1m.cumsum()                              # residual level, in bp

    def curves(s: pd.Series) -> pd.DataFrame:
        rows = {}
        for o in mondays:
            if len(s.loc[o - pd.Timedelta(minutes=10):o]) == 0:
                continue                                                        # no quote just before the open, so no reference price
            rows[o] = (s.asof(o + offsets) - s.asof(o)).abs().to_numpy()        # |price - price at the open|, direction ignored
        cv = pd.DataFrame(rows, index=grid).T
        cv["stage"] = pd.qcut(cv.index.to_series().rank(method="first"), 2, labels=stages)    # halves by date
        return cv

    fig, axd = plt.subplot_mosaic([assets, [f"{target} residual"] * 4], figsize=(16, 9), layout="constrained")
    print("mean |move| from the anchor price (bp) at 60 / 30 / 5 min before the anchor")
    for name, ax in axd.items():
        cv = curves(series[name])
        for st, c in zip(stages, colors):
            d = cv[cv.stage == st].drop(columns="stage")
            ax.plot(grid, d.mean().values, color=c, lw=2, label=f"{st} (n={len(d)}, {d.index[0]:%d %b} to {d.index[-1]:%d %b})")
            if name not in assets:
                ax.plot(grid, d.median().values, color=c, lw=1, ls="--", alpha=0.7)      # medians only on the residual, the single assets are busy enough
            m = d.mean()
            print(f"{name:14s} {st:7s} n={len(d):2d}  {m[-60]:6.1f} {m[-30]:6.1f} {m[-5]:6.1f}")
        ax.axvline(0, color="black", lw=1)
        ax.set_xlim(grid[0], grid[-1])
        ax.set_ylim(bottom=0)
        ax.set_title(name + (" (Korean)" if name in KR else " (U.S.)" if name in assets else ""))
        ax.set_xlabel("minutes from the anchor")
        ax.legend(fontsize=8, loc="upper left")
    axd[assets[0]].set_ylabel("mean |move| from the anchor price (bp)")
    axd[f"{target} residual"].set_ylabel("mean |move| from the anchor price (bp)")
    fig.suptitle("How far the price is from where it settles when the external feed takes over on a Monday\n"
                 "anchor = first external-tracked price of the week; solid: mean, dashed: median (residual only)")

    if as_png:
        plt.savefig("images/Part3_reopen_profile.png", dpi=200)
        plt.close(fig)
    else:
        plt.show()


if __name__ == "__main__":      # so Part4_plots.py can import the helpers without redrawing everything
    real_residuals("DRAM", True)
    residual_histogram("DRAM", True)
    hero_ratio("DRAM", True)
    reopen_profile("DRAM", True)

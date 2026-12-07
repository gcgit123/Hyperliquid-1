"""
Part 4: a long moving average on the residual (window justified by variance ratios), ad hoc +-2 bands,
and a simple band strategy: enter at +-2, exit at 0, weights refitted as before, taker fees.

The strategy is an illustration of the decomposition, not a tuned or live configuration.
"""

import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from Part3_plots import build_residual, get_mids, CLEAN_DATA, REFIT_BARS, UNIVERSE   # same out-of-sample PCA hedge as Part 3 (refit every REFIT_BARS bars)

MA_HOURS = 180
MA_BARS = MA_HOURS * 4          # 15-min bars
BAND = 2.0                      # ad hoc: enter at +-2 sd of the residual around its MA
FEE = 0.00009                   # taker fee, 0.009% of every dollar traded, on every leg
NOTIONAL = 1000                 # dollars of target in each position; the hedge legs are sized by the weights


VR_BARS = np.array([1, 2, 4, 8, 16, 24, 48, 96, 192, 288, 384, 480, 576, 720, 864, 1008, 1200, 1440])   # horizons in 15-min bars, out to 15 days
VR_TICKS = [(0.25, "15m"), (1, "1h"), (4, "4h"), (12, "12h"), (24, "24h"), (72, "72h"), (180, "180h"), (360, "360h")]


def draw_vr_fan(ax, hedged: pd.Series, window_days: int = 60, step_days: int = 7):
    """Draw VR(k) for overlapping date windows on ax, one curve per window, red (early) to blue (late). Returns (colormap, window centres)."""
    bars = window_days * 96
    starts = range(0, len(hedged) - bars + 1, step_days * 96)
    cmap = plt.get_cmap("coolwarm_r")                                       # red = early, blue = late, like the other plots
    mids = []
    for i in starts:
        r = hedged.iloc[i:i + bars]
        vr = [r.cumsum().diff(k).var() / (k * r.var()) for k in VR_BARS]
        mids.append(r.index[len(r) // 2])
        ax.plot(VR_BARS / 4, vr, color=cmap(i / (len(hedged) - bars)), lw=1.6, alpha=0.9)
    ax.axhline(1, color="grey", lw=0.8, ls="--")
    ax.set_xscale("log")
    ax.set_xticks([t for t, _ in VR_TICKS])
    ax.set_xticklabels([l for _, l in VR_TICKS])
    ax.set_xlabel("horizon k")
    ax.set_ylabel("VR(k)")
    return cmap, mids


def add_fan_colorbar(fig, ax, cmap, mids):
    cb = fig.colorbar(plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(0, 1)), ax=ax, ticks=[0, 0.5, 1], pad=0.01)
    cb.ax.set_yticklabels([f"{mids[0]:%d %b}", f"{mids[len(mids) // 2]:%d %b}", f"{mids[-1]:%d %b}"])
    cb.set_label("window centre")


def residual_signal(target: str = "DRAM", hedged: pd.Series | None = None, weights: pd.DataFrame | None = None) -> pd.DataFrame:
    """Hedged return, weights, residual level, its 180h MA, deviation in bp, rolling sd of the deviation, and the z-score.
    hedged / weights: given by the placebo (scrambled legs); left out, the real hedge is built."""
    if hedged is None:
        hedged, weights, _ = build_residual(target)
    level = hedged.cumsum()
    dev = (level - level.rolling(MA_BARS).mean()) * 1e4                 # residual minus its moving average, bp
    sd = dev.rolling(MA_BARS).std()                                     # same window: how far the residual normally strays
    out = pd.DataFrame({"ret": hedged, "level": level * 1e4, "ma": level.rolling(MA_BARS).mean() * 1e4,
                        "dev": dev, "sd": sd, "z": dev / sd})
    return out, weights


def residual_ma(target: str = "DRAM", as_png: bool = False):
    """Top: the residual with its 180h moving average. Bottom: the VR(k) fan, with the 180h window marked."""
    sig, _ = residual_signal(target)
    fig, axes = plt.subplots(2, 1, figsize=(12, 9), layout="constrained")
    ax = axes[0]
    ax.plot(sig.index, sig.level, color="grey", lw=1, label=f"{target} residual (cumulative hedged return)")
    ax.plot(sig.index, sig.ma, color="black", lw=2, label=f"{MA_HOURS}h moving average")
    ax.set_ylabel("residual level (bp)")
    ax.set_title(f"{target}: residual and its {MA_HOURS}h moving average")
    ax.legend()

    ax = axes[1]
    cmap, mids = draw_vr_fan(ax, sig.ret)                               # overlapping 60-day windows
    ax.axvline(MA_HOURS, color="black", ls="--", lw=1.2)
    ax.annotate(f"{MA_HOURS}h", (MA_HOURS, 0.95), textcoords="offset points", xytext=(4, 0), va="top")
    ax.set_title("variance ratio of the residual in overlapping 60-day windows (1 = random walk)")
    add_fan_colorbar(fig, ax, cmap, mids)

    if as_png:
        plt.savefig(f"images/Part4_residual_ma_{target}.png", dpi=200)
        plt.close(fig)
    else:
        plt.show()


def residual_bands(target: str = "DRAM", as_png: bool = False):
    sig, _ = residual_signal(target)
    sig = sig.dropna()

    fig, ax = plt.subplots(figsize=(12, 5), layout="constrained")
    ax.plot(sig.index, sig.dev, color="black", lw=0.8, label="residual minus its moving average")
    ax.plot(sig.index, BAND * sig.sd, color="red", lw=1.2, ls="--", label=f"+{BAND:.0f} sd (ad hoc)")
    ax.plot(sig.index, -BAND * sig.sd, color="red", lw=1.2, ls="--", label=f"-{BAND:.0f} sd")
    ax.axhline(0, color="green", lw=1.2, label="0 (the moving average)")
    ax.set_ylabel("bp")
    ax.set_title(f"{target}: residual around its {MA_HOURS}h moving average, with +-{BAND:.0f} sd bands")
    ax.legend(loc="upper right")

    if as_png:
        plt.savefig(f"images/Part4_bands_{target}.png", dpi=200)
        plt.close(fig)
    else:
        plt.show()


def half_spreads(assets: list[str]) -> pd.DataFrame:
    """Half-spread as a fraction of price, last quote of each 15-min bar."""
    d = CLEAN_DATA[CLEAN_DATA.asset.isin(assets)]
    hs = ((d.ask - d.bid) / (d.ask + d.bid)).rename("hs").to_frame().assign(asset=d.asset)       # (ask - bid) / 2 / mid
    return hs.pivot(columns="asset", values="hs").resample("15min").last()


def band_backtest(target: str = "DRAM", hedged: pd.Series | None = None, weights: pd.DataFrame | None = None,
                  half_sp: pd.DataFrame | None = None) -> pd.DataFrame:
    """Long the residual below -2 sd, short above +2 sd, flat at 0. Position set at a bar's close earns the next bar's return.
    hedged / weights / half_sp: given by the placebo (scrambled legs); left out, the real ones are used."""
    sig, weights = residual_signal(target, hedged, weights)
    z = sig.z

    state, pos = 0, []
    for v in z.values:
        if np.isnan(v):
            state = 0
        elif state == 0:
            state = 1 if v < -BAND else (-1 if v > BAND else 0)
        elif (state == 1 and v >= 0) or (state == -1 and v <= 0):
            state = 0
        pos.append(state)
    pos = pd.Series(pos, index=z.index)

    held = pos.shift(1).fillna(0)                                       # the position held during each bar
    W = weights.reindex(z.index)                                        # the hedge weights in force during each bar (per $1 of target)
    prev_held, prev_W = held.shift(1).fillna(0), W.shift(1).fillna(W.iloc[0])
    # dollars traded per $1 of target, leg by leg: the target, and every hedge leg (entry, exit, and any weight change while holding)
    legs = pd.concat([(held - prev_held).abs().rename(target),
                      (W.mul(held, axis=0) - prev_W.mul(prev_held, axis=0)).abs()], axis=1)
    half_sp = half_spreads(list(legs.columns)) if half_sp is None else half_sp[list(legs.columns)]
    half = half_sp.reindex(z.index).ffill().shift(1)                    # half-spread at the bar the trade is made on (its close)

    out = pd.DataFrame({"held": held, "gross": held * sig.ret * NOTIONAL,
                        "fees": legs.sum(axis=1) * FEE * NOTIONAL,
                        "spread": (legs * half).sum(axis=1) * NOTIONAL})        # crossing the spread costs half of it, on every dollar traded
    out["net"] = out.gross - out.fees - out.spread
    return out


def equity_curve(target: str = "DRAM", as_png: bool = False):
    bt = band_backtest(target).iloc[MA_BARS * 2:]                       # start once the MA and its sd both exist
    entries = ((bt.held != 0) & (bt.held.shift(1).fillna(0) == 0)).sum()
    hours_in = (bt.held != 0).sum() / 4
    print(f"{target}: {entries} trades | in market {hours_in / (len(bt) / 4):.0%} of the time | "
          f"gross ${bt.gross.sum():,.0f} | fees ${bt.fees.sum():,.0f} | half-spread ${bt.spread.sum():,.0f} | net ${bt.net.sum():,.0f}  (on ${NOTIONAL:,} of {target})")

    fig, ax = plt.subplots(figsize=(12, 5), layout="constrained")
    ax.plot(bt.index, bt.gross.cumsum(), color="grey", lw=1.5, label="before fees")
    ax.plot(bt.index, (bt.gross - bt.fees).cumsum(), color="tab:blue", lw=1.8, label="after taker fees (0.009% per side, every leg)")
    ax.plot(bt.index, bt.net.cumsum(), color="black", lw=2.2, label="after fees and crossing the half-spread")
    ax.axhline(0, color="grey", lw=0.8)
    ax.set_ylabel(f"cumulative profit (\\$, on \\${NOTIONAL:,} of {target})")          # \\$ so matplotlib does not read it as maths
    ax.set_title(f"{target}: enter at +-{BAND:.0f} sd, exit at 0, hedge refitted every {REFIT_BARS} bars")
    ax.legend()

    if as_png:
        plt.savefig(f"images/Part4_equity_{target}.png", dpi=200)
        plt.close(fig)
    else:
        plt.show()


def daily_cost_z(assets: list[str]) -> pd.DataFrame:
    """Per asset and day: z-score of the mean log half-spread and of the mean log touch size (USD), standardised across the days."""
    out = {}
    for a in assets:
        d = CLEAN_DATA[CLEAN_DATA.asset == a]
        mid = (d.ask + d.bid) / 2
        half_spread = np.log(((d.ask - d.bid) / 2 / mid * 1e4).where(lambda x: x > 0))   # log half-spread (bp): the raw spread is too skewed to standardise
        touch = np.log(((d.bid_sz * d.bid + d.ask_sz * d.ask) / 2).where(lambda x: x > 0))   # log USD resting at the touch
        daily = pd.DataFrame({"spread": half_spread.resample("1D").mean(), "size": touch.resample("1D").mean()}).dropna()
        out[a] = (daily - daily.mean()) / daily.std()                                # across days: mean 0, sd 1
    return pd.concat(out, axis=1)


def cost_index(target: str = "DRAM", as_png: bool = False):
    """Cost proxy for target + hedge legs = z(log half-spread) - z(log touch size): a wide spread or a thin touch both push it up."""
    legs = [a for a in UNIVERSE[target] if a != target]
    z = daily_cost_z([target] + legs)
    _, weights, _ = build_residual(target)
    w = weights.abs().resample("1D").mean().dropna()                               # hedge weights in force each day (per $1 of target)
    z = z.loc[w.index.intersection(z.index)]
    w = w.loc[z.index]
    total = (1 + w.sum(axis=1))
    spread = (z[(target, "spread")] + sum(w[l] * z[(l, "spread")] for l in legs)) / total
    size = (z[(target, "size")] + sum(w[l] * z[(l, "size")] for l in legs)) / total
    cost = spread - size

    fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True, layout="constrained")
    top, bot = axes
    top.plot(spread.index, spread, color="red", lw=1, alpha=0.7, label="log half-spread (z)")
    top.plot(size.index, -size, color="blue", lw=1, alpha=0.7, label="thin touch = minus touch size (z)")
    bot.plot(cost.index, cost, color="grey", lw=0.8, alpha=0.6, label="sum, daily")
    bot.plot(cost.index, cost.rolling(7, center=True).mean(), color="black", lw=2.5, label="sum, 7-day mean")
    for ax in axes:
        ax.axhline(0, color="grey", lw=0.8, ls="--")
        ax.set_ylabel("z-score (sd across days)")
        ax.legend(loc="upper right")
    top.set_title(f"{target} + hedge legs, weighted by the hedge: execution cost proxy, spread plus thinness, standardised")
    bot.set_title("sum of the two")

    if as_png:
        plt.savefig(f"images/Part4_cost_{target}_legs_two.png", dpi=200)
        plt.close(fig)
    else:
        plt.show()


PLACEBO_RUNS = 500
PLACEBO_SEED = 2026


def _week_keys(idx: pd.DatetimeIndex):
    start = idx.normalize() - pd.to_timedelta(idx.weekday, unit="D")      # the Monday 00:00 that starts each row's week
    return start, idx - start                                             # (the row's week, its time within the week)


def _scramble(df: pd.DataFrame, order: np.ndarray, weeks: list) -> pd.DataFrame:
    """Week k of the result is week order[k] of df, rows matched by weekday and clock time: each series keeps its own sessions and weekends."""
    start, off = _week_keys(df.index)
    src = {w: df[start == w].set_axis(off[start == w]) for w in weeks}
    return pd.concat([src[weeks[order[k]]].reindex(off[start == w]).set_axis(df.index[start == w]) for k, w in enumerate(weeks)])


def _derange(rng, n: int) -> np.ndarray:
    """A random order of the n weeks in which no week stays where it was."""
    while True:
        p = rng.permutation(n)
        if (p != np.arange(n)).all():
            return p


def _summarise(bt: pd.DataFrame, hedged: pd.Series, own: pd.Series) -> dict:
    mid = bt.index[len(bt) // 2]                                          # the two halves of the backtest
    first, second = hedged.index < mid, hedged.index >= mid
    return {"net": bt.net.sum(), "gross": bt.gross.sum(),
            "trades": int(((bt.held != 0) & (bt.held.shift(1).fillna(0) == 0)).sum()),
            "net_first": bt.net[bt.index < mid].sum(), "net_second": bt.net[bt.index >= mid].sum(),
            "ratio_first": hedged[first].std() / own[first].std(),         # hedged sd / the target's own sd: 1 = the hedge removes nothing
            "ratio_second": hedged[second].std() / own[second].std(),
            "curve": bt.net.cumsum().resample("1D").last().ffill()}


def placebo_runs(target: str = "DRAM", n: int = PLACEBO_RUNS, seed: int = PLACEBO_SEED, refresh: bool = False) -> dict:
    """Rerun the band strategy n times with the hedge legs, and their half-spreads, scrambled in whole-week blocks.
    The target, the PCA hedge, the 180h MA, the bands and the costs are all unchanged: only the link between the target and its legs is broken.
    Also runs the real hedge and the target alone (no hedge). About a second a run, so the result is cached in cache/."""
    path = f"cache/placebo_{target}_{n}_{seed}.pkl"
    if os.path.exists(path) and not refresh:
        return pd.read_pickle(path)

    assets = [target] + [a for a in UNIVERSE[target] if a != target]
    legs = assets[1:]
    rets = np.log(get_mids(assets, "15min")).diff().dropna()               # the same input build_residual uses
    hs = half_spreads(assets)
    weeks = sorted(_week_keys(rets.index)[0].unique())

    def run(r: pd.DataFrame, h_sp: pd.DataFrame, alone: bool = False) -> dict:
        hedged, weights, _ = build_residual(target, r)
        own = r[target].reindex(hedged.index)
        if alone:
            hedged, weights = own, weights * 0.0                            # no hedge: trade the target's own price
        bt = band_backtest(target, hedged, weights, h_sp).iloc[MA_BARS * 2:]
        return _summarise(bt, hedged, own)

    rng = np.random.default_rng(seed)
    runs = []
    for _ in range(n):
        order = _derange(rng, len(weeks))
        r, h = rets.copy(), hs.copy()
        r[legs] = _scramble(rets[legs], order, weeks).fillna(0.0).to_numpy()
        h[legs] = _scramble(hs[legs], order, weeks).ffill().bfill().to_numpy()
        runs.append(run(r, h))
    out = {"real": run(rets, hs), "alone": run(rets, hs, alone=True), "runs": runs}
    os.makedirs("cache", exist_ok=True)
    pd.to_pickle(out, path)
    return out


def placebo(target: str = "DRAM", as_png: bool = False):
    """Left: cumulative net profit of every placebo (grey), the target alone (blue) and the real hedge (black). Right: final profits."""
    res = placebo_runs(target)
    real, alone, runs = res["real"], res["alone"], res["runs"]
    nets = np.array([r["net"] for r in runs])
    first, second = np.array([r["net_first"] for r in runs]), np.array([r["net_second"] for r in runs])
    print(f"{len(runs)} placebos | real ${real['net']:.0f}, beaten by {(nets >= real['net']).sum()} of them ({np.mean(nets < real['net']):.0%} below it) | "
          f"placebo mean ${nets.mean():.0f} (sd {nets.std():.0f}, 5th-95th pct {np.percentile(nets, 5):.0f} to {np.percentile(nets, 95):.0f}) | {target} alone ${alone['net']:.0f}")
    print(f"first half: real ${real['net_first']:.0f}, alone ${alone['net_first']:.0f}, placebo mean ${first.mean():.0f} | "
          f"second half: real ${real['net_second']:.0f}, alone ${alone['net_second']:.0f}, placebo mean ${second.mean():.0f} | "
          f"placebos that lose ground between the halves: {np.mean(second < first):.0%}")
    print(f"hedged sd / own sd, first and second half: real {real['ratio_first']:.2f} and {real['ratio_second']:.2f} "
          f"(variance removed {1 - real['ratio_first'] ** 2:.0%} and {1 - real['ratio_second'] ** 2:.0%}) | "
          f"placebo {np.mean([r['ratio_first'] for r in runs]):.2f} and {np.mean([r['ratio_second'] for r in runs]):.2f}")

    fig, axes = plt.subplots(1, 2, figsize=(15, 5), gridspec_kw={"width_ratios": [2, 1]}, layout="constrained")
    ax = axes[0]
    for r in runs:
        ax.plot(r["curve"].index, r["curve"].values, color="grey", lw=0.4, alpha=0.25)
    ax.plot([], [], color="grey", lw=1, label=f"{len(runs)} placebos: hedge legs scrambled")
    ax.plot(alone["curve"].index, alone["curve"].values, color="tab:blue", lw=1.8, label=f"{target} alone, no hedge (\\${alone['net']:.0f})")
    ax.plot(real["curve"].index, real["curve"].values, color="black", lw=2.4, label=f"real hedge (\\${real['net']:.0f})")
    ax.axhline(0, color="grey", lw=0.8)
    ax.set_ylabel(f"cumulative net profit (\\$, on \\${NOTIONAL:,} of {target})")
    ax.set_title(f"{target}: the same strategy with the hedge legs scrambled in whole-week blocks")
    ax.legend(loc="upper left")

    ax = axes[1]
    ax.hist(nets, bins=40, color="grey", alpha=0.7, label="placebos")
    ax.axvline(alone["net"], color="tab:blue", lw=1.8, label=f"{target} alone")
    ax.axvline(real["net"], color="black", lw=2.4, label="real hedge")
    ax.set_xlabel("final net profit (\\$)")
    ax.set_ylabel("number of placebos")
    ax.set_title("final profit, placebos against the real hedge")
    ax.legend()

    if as_png:
        plt.savefig(f"images/Part4_placebo_{target}.png", dpi=200)
        plt.close(fig)
    else:
        plt.show()


if __name__ == "__main__":
    residual_ma("DRAM", True)
    residual_bands("DRAM", True)
    equity_curve("DRAM", True)
    placebo("DRAM", True)
    cost_index("DRAM", True)

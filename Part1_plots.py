"""

Creating the liquidity plots for the assets over time

"""


import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


from paths import DATA_PATH
PATH_TO_DATA = DATA_PATH   # includes btc_vol_1h (see add_btc_volume.py)
KR = {"SMSN", "SKHX"}
DROP_ASSETS = ["EWY"]   # not used in Part 1
# 25 May plus the frozen-quote days (more than half of an asset's 1-minute rows with an unchanged bid and ask):
# DRAM 4 May; SKHX and SMSN 9-10 May and 6 Jun; MU 10 Oct. Removed for every asset.
EXCLUDE_DAYS = pd.to_datetime(["2026-05-04", "2026-05-09", "2026-05-10", "2026-05-25", "2026-06-06", "2026-10-10"])


def load() -> pd.DataFrame:
    all_data = pd.read_parquet(path = PATH_TO_DATA)
    all_data = all_data[~all_data["asset"].isin(DROP_ASSETS)]
    all_data["ts"] = pd.to_datetime(all_data["ts"], unit="s")
    all_data = all_data.set_index("ts").sort_index()
    # days in EXCLUDE_DAYS (25 May and the frozen-quote days) are removed for every asset
    return all_data[~all_data.index.normalize().isin(EXCLUDE_DAYS)]


CLEAN_DATA = load()


def plot_per_asset_spreads(as_png: bool = False):
    our_a = list(CLEAN_DATA.asset.unique())
    name_to_spr = {}
    name_to_avr = {}
    for a in our_a:
        bids =  CLEAN_DATA.bid[CLEAN_DATA.asset==a]; asks = CLEAN_DATA.ask[CLEAN_DATA.asset==a]
        raw_spr = (asks - bids)
        mids = (asks + bids)  / 2
        spreads = raw_spr / mids * 1e4 # in bps (0.01%)
        name_to_spr[a] = spreads
        name_to_avr[a] = spreads.rolling("7D").mean()
    
    fig, axes = plt.subplots(2, 3, figsize=(14, 7), sharex=True, layout="constrained")

    for ax, (a, series) in zip(axes.flat, name_to_avr.items()):
        if a in KR:
            c = "red"
        else:
            c = "blue"
        ax.plot(series.index, series.values, color = c)
        ax.set_title(a)
        ax.set_ylabel("spread (bp)")

    for ax in axes.flat[len(name_to_avr):]:
        ax.set_visible(False)   # 5 assets on a 2x3 grid

    fig.suptitle("7-day average spread - Red: Korean, Blue: U.S.")
    fig.autofmt_xdate()

    

    if as_png:
        plt.savefig("images/Liquidity_plots.png")
    else:
        plt.show()
       

def plot_per_asset_volume(as_png: bool = False):
    our_a = list(CLEAN_DATA.asset.unique())
    
    name_to_vol = {}
    name_to_avr = {}
    for a in our_a:
        d = CLEAN_DATA[CLEAN_DATA.asset==a]
        # vol_1h is only filled on the first row of each hour (coins), so drop the empty rows first
        mids = (d.ask + d.bid) / 2
        vols = (d.vol_1h * mids).dropna()          # USD traded in that hour
        name_to_vol[a] = vols
        name_to_avr[a] = vols.rolling("7D").mean() # average hourly USD volume over 7 days

    fig, axes = plt.subplots(2, 3, figsize=(14, 7), sharex=True, layout="constrained")

    for ax, (a, series) in zip(axes.flat, name_to_avr.items()):
        if a in KR:
            c = "red"
        else:
            c = "blue"
        ax.plot(series.index, series.values, color = c)
        ax.set_title(a)
        ax.set_ylabel("hourly volume (USD m)")
        ax.yaxis.set_major_formatter(lambda x, pos: f"{x/1e6:g}")   # ticks in millions, no 1e7 offset label

    for ax in axes.flat[len(name_to_avr):]:
        ax.set_visible(False)   # 5 assets on a 2x3 grid

    fig.suptitle("7-day average hourly volume - Red: Korean, Blue: U.S.")
    fig.autofmt_xdate()

    if as_png:
        plt.savefig("images/Liquidity_plots_volume.png")
    else:
        plt.show()


def plot_volume_regression(as_png: bool = False):
    """log(hourly USD volume) against time, one panel per asset, with an OLS line.
    Title carries the slope (log points per 30 days, with the implied % change) and R^2."""
    our_a = list(CLEAN_DATA.asset.unique())

    fig, axes = plt.subplots(2, 3, figsize=(14, 7), sharex=True, layout="constrained")

    for ax, a in zip(axes.flat, our_a + ["BTC"]):
        if a == "BTC":
            # Binance BTCUSDT perp, USD volume of the hour, taken on the same hourly rows as the xyz volumes
            d = CLEAN_DATA[CLEAN_DATA.asset == our_a[0]]
            vols = d.btc_vol_1h[d.vol_1h.notna()].dropna()
            title, c = "BTC (Binance perp)", "black"
        else:
            d = CLEAN_DATA[CLEAN_DATA.asset == a]
            mids = (d.ask + d.bid) / 2
            vols = (d.vol_1h * mids).dropna()            # USD traded in that hour
            title, c = a, ("red" if a in KR else "blue")
        vols = np.log(vols[vols > 0])                    # log(USD); zero-volume hours can't be logged

        days = (vols.index - vols.index[0]).total_seconds().to_numpy() / 86400
        slope, intercept = np.polyfit(days, vols.to_numpy(), 1)
        fitted = intercept + slope * days
        ss_res = ((vols.to_numpy() - fitted) ** 2).sum()
        ss_tot = ((vols.to_numpy() - vols.mean()) ** 2).sum()
        r2 = 1 - ss_res / ss_tot

        ax.scatter(vols.index, vols.values, s=3, alpha=0.25, color=c)
        ax.plot(vols.index, fitted, color="orange" if a == "BTC" else "black", lw=1.5)
        m = slope * 30
        ax.set_title(f"{title}\nslope {m:+.3f} per 30d (≈{np.expm1(m) * 100:+.0f}%),  R² {r2:.3f}")
        ax.set_ylabel("log hourly volume (log USD)")

    fig.suptitle("Log hourly volume over time with linear fit - Red: Korean, Blue: U.S., Black: BTC")
    fig.autofmt_xdate()

    if as_png:
        plt.savefig("images/Liquidity_plots_volume_regression.png")
    else:
        plt.show()


def plot_per_asset_volatility(as_png: bool = False):
    """7-day rolling standard deviation of hourly log mid returns, one panel per equity, in bp."""
    our_a = list(CLEAN_DATA.asset.unique())

    fig, axes = plt.subplots(2, 3, figsize=(14, 7), sharex=True, layout="constrained")

    for ax, a in zip(axes.flat, our_a):
        d = CLEAN_DATA[CLEAN_DATA.asset == a]
        mids = ((d.ask + d.bid) / 2).resample("1h").last()
        # empty hours (incl. 25 May) stay NaN, so no return is taken across a gap
        rets = np.log(mids).diff() * 1e4
        vol = rets.rolling("7D", min_periods=72).std()     # needs at least 3 days of hours

        ax.plot(vol.index, vol.values, color="red" if a in KR else "blue")
        ax.set_title(a)
        ax.set_ylabel("std of hourly returns (bp)")
        ax.set_ylim(bottom=0)

    for ax in axes.flat[len(our_a):]:
        ax.set_visible(False)   # 5 assets on a 2x3 grid

    fig.suptitle("7-day rolling std of hourly returns - Red: Korean, Blue: U.S.")
    fig.autofmt_xdate()

    if as_png:
        plt.savefig("images/Liquidity_plots_volatility.png")
    else:
        plt.show()


def hourly_log_volumes() -> dict:
    """log(USD volume of the hour) per asset, plus BTC, on the same hourly rows."""
    out = {}
    for a in CLEAN_DATA.asset.unique():
        d = CLEAN_DATA[CLEAN_DATA.asset == a]
        v = (d.vol_1h * (d.ask + d.bid) / 2).dropna()
        out[a] = np.log(v[v > 0])
    d = CLEAN_DATA[CLEAN_DATA.asset == list(out)[0]]
    b = d.btc_vol_1h[d.vol_1h.notna()].dropna()
    out["BTC"] = np.log(b[b > 0])
    return out


def volume_trend_tests(hac_lags: int = 168) -> pd.DataFrame:
    """Test the slope of log volume on time (days).
    BTC: H0 slope = 0, two-sided.  xyz assets: H0 slope <= 0 vs H1 slope > 0, one-sided.
    Two versions of the standard error: plain OLS on the hourly points, and Newey-West
    (168 lags = one week of hours) because hourly volume is strongly autocorrelated and has a weekly cycle."""
    import statsmodels.api as sm
    rows = []
    for a, v in hourly_log_volumes().items():
        days = (v.index - v.index[0]).total_seconds().to_numpy() / 86400
        X = sm.add_constant(days)
        for name, fit in [("OLS", sm.OLS(v.to_numpy(), X).fit()),
                          (f"Newey-West {hac_lags}h", sm.OLS(v.to_numpy(), X).fit(cov_type="HAC", cov_kwds={"maxlags": hac_lags}))]:
            b, t, p2 = fit.params[1], fit.tvalues[1], fit.pvalues[1]
            if a == "BTC":
                p, test = p2, "slope != 0"
            else:
                p, test = (p2 / 2 if b > 0 else 1 - p2 / 2), "slope > 0"
            rows.append({"asset": a, "test": test, "se": name, "slope/30d": b * 30, "t": t, "p": p, "p<0.05": p < 0.05})
    res = pd.DataFrame(rows)
    print(res.to_string(index=False, float_format=lambda x: f"{x:.4g}"))
    return res


if __name__ == "__main__":
    plot_per_asset_spreads(True)
    plot_per_asset_volume(True)
    plot_volume_regression(True)
    plot_per_asset_volatility(True)

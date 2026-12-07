# The efficiency of TradFi perpetual futures from a Statistical Arbitrage Perspective

**This looks at the efficiency of perpetual futures tracking traditional markets, using statistical relationships common in statistical arbitrage. These proved useful because, without an external price source, they give an idea of how different assets should be priced relative to each other.**

![Hedged volatility as a share of DRAM's own volatility, by month](images/Part3_hero_DRAM.png)

*Top: the volatility of the hedged series (the residuals) as a ratio of the target asset's own volatility. Bottom: the two shown separately, to make the effect clearer.*

## What this is

**This plot provides the main premise of the research. It displays the overarching story of Trade[XYZ]'s deployed markets on Hyperliquid being more efficiently priced over time: the residuals created by a simple statistical arbitrage methodology shrink, separately from the volatility of the underlying target asset. We use the Roundhill DRAM ETF, hedged with some of its constituents, as the example strategy. We see the strategy's edge decay over the span of the data, as well as the size of the residuals underlying it, despite, as the plot above shows, DRAM's own volatility not experiencing the same effect. This gives the impression of increasing efficiency. However, caveats are made: the strategy's edge decaying can only be said to be weak evidence of this.**

## The notebooks

Run them in order. Each one imports its plotting code from the matching `PartN_plots.py` file.

| Notebook | What it covers |
|---|---|
| [Part 1](Part_1.ipynb) | Liquidity of Trade[XYZ]'s perpetual futures: spreads, volume, volatility. |
| [Part 2](Part_2.ipynb) | Statistical arbitrage from first principles: the Ornstein-Uhlenbeck process, drift and moving-average anchors (simulated data only). |
| [Part 3](Part_3.ipynb) | A real example, DRAM: PCA hedge weights, residuals over time, out-of-hours pricing and volatility control. |
| [Part 4](Part_4.ipynb) | Alpha decay in practice: choosing the moving average, costs, a band strategy, and a placebo test. |
| [Part 5](Part_5.ipynb) | Caveats, conclusion and references. |

## Data

The data set is **not included** in this repository. **Some of it is paid for, specifically Hydromancer's. Use the links and resources below to access the datasets I use.**

- **Quotes:** 1-minute best bid and offer, and size at the touch, for the Trade[XYZ] (`xyz`) perpetuals DRAM, MU, SKHX, SNDK and SMSN on Hyperliquid, from [Hydromancer's Reservoir](https://docs.hydromancer.xyz/reservoir) archive. **This is not included as the data is not free. It is stored in Amazon S3 buckets and the requester of the data pays.**
- **Period:** 4 May to 19 November 2026.
- **Hourly volume:** Hyperliquid's public hourly candles. **Collected from Hyperliquid's info API endpoint. It only provides the latest 5000 bars, so depending on when you read this it may no longer reach back to the start of the data.**
- **Bitcoin volume:** Binance BTCUSDT perpetual 1-minute klines, added to the data by [add_btc_volume.py](add_btc_volume.py).
- **Cleaning:** 25 May (a US holiday on which DRAM's quote was pinned) and the days on which more than half of an asset's 1-minute rows had an unchanged bid and ask (4, 9 and 10 May, 6 June, 10 October) are removed for every asset. See `EXCLUDE_DAYS` in [Part3_plots.py](Part3_plots.py).
- **Format:** one parquet file, `xyzPerp.parquet`, with columns `ts` (unix seconds), `exch`, `asset`, `bid`, `ask`, `bid_sz`, `ask_sz` (touch sizes), `vol_1h` and `btc_vol_1h`. The file also holds EWY, which the notebooks do not use.


Put the file at `data/xyzPerp.parquet`, or set the environment variable `XYZ_DATA` to its path (see [paths.py](paths.py)).

## Running it

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
jupyter lab
```

- Tested with Python 3.12.
- The notebooks are run from this folder, because the plots read and write `images/` and `cache/` by relative path.
- The first run of the placebo in Part 4 takes about 7 minutes. The result is cached in `cache/`, so later runs are instant. Delete the cache file to recompute it.
- Part 2 uses simulated data only and runs without the data file.

## Method in brief

- **Hedge:** the first principal component of 15-minute log returns across DRAM and its constituents (MU, SKHX, SNDK, SMSN) gives the hedge weights. They are fitted on the previous 768 bars (8 days) and refitted every 24 bars (6 hours), so the residual is always out of sample.
- **Strategy illustration:** the residual is compared with its 180-hour moving average. Enter at ±2 rolling standard deviations and exit at the moving average. Profit is on a notional of \$1,000 of DRAM.
- **Costs:** a taker fee of 0.009% per leg, plus the half-spread, charged on every leg traded.
- **Placebo:** the hedge legs' returns are shuffled in whole-week blocks, 500 times with a fixed seed, with DRAM left in place, and the same pipeline is re-run.

Full details and the reasoning are in the notebooks.

## Limitations

About six and a half months of data, one basket hedging one ETF, no held-out test period, and a moving-average window chosen by eye. The placebo has 29 weeks to shuffle and the strategy took 33 trades, so the equity curve alone is weak evidence. Funding and execution delay are not modelled. Part 5 sets out the caveats in full.


## How this was made

**This was private research into algorithmic trading strategies and statistical analysis of time series. However, as the provided example, along with most adjacent ones, has lost its edge, I thought it would be worth publishing. Claude by Anthropic was used throughout to speed up much of the process, with research, proofreading and data wrangling.**

## Disclaimer

This is research and education, not investment advice. Nothing here is a recommendation to trade any instrument.

## Licence

Released under the [MIT Licence](LICENSE). The licence covers the code and text in this repository, not the data, which is not included.

## Credits

- Data: [Hydromancer](https://docs.hydromancer.xyz/reservoir), Hyperliquid and Binance public APIs.
- Venue: [Hyperliquid](https://hyperfoundation.org/) and [trade[XYZ]](https://docs.trade.xyz/).
- Full references are at the end of [Part 5](Part_5.ipynb).

## Contact

**George Clack on LinkedIn
https://www.linkedin.com/in/george-clack-077865255/**

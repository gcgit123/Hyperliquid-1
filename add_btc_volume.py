"""
Add Binance BTCUSDT perp volume to the xyz data as a column: btc_vol_1h.

btc_vol_1h = USD (quote) volume traded on Binance BTCUSDT USDT-M perps over the 60 one-minute
bars that closed before the row's timestamp, i.e. [ts - 1h, ts). On the top-of-hour rows (where
vol_1h is filled) this is the hour that just finished.

Source: 1-minute klines, local copy to 1 Nov 2026, then the free public Binance futures API
for the rest. The column is written into xyzPerp.parquet itself (safe to rerun: it is overwritten).
"""

import os
import time
import pandas as pd
import requests

from paths import DATA_PATH

# Optional local copy of the 1-minute BTCUSDT klines (index = open time, column quote_volume).
# If it is not set, everything is fetched from the public Binance API.
LOCAL_KLINES = os.environ.get("BTC_KLINES")
SRC = DATA_PATH
OUT = SRC
URL = "https://fapi.binance.com/fapi/v1/klines"


def fetch(start_ms: int, end_ms: int) -> pd.Series:
    rows = []
    while start_ms < end_ms:
        r = requests.get(URL, params={"symbol": "BTCUSDT", "interval": "1m",
                                      "startTime": start_ms, "endTime": end_ms, "limit": 1500}, timeout=20)
        r.raise_for_status()
        batch = r.json()
        if not batch:
            break
        rows += [(b[0], float(b[7])) for b in batch]       # open time (ms), quote volume (USD)
        start_ms = batch[-1][0] + 60_000
        time.sleep(0.2)
    s = pd.DataFrame(rows, columns=["t", "q"])
    s["t"] = pd.to_datetime(s["t"], unit="ms")
    return s.set_index("t")["q"]


xyz = pd.read_parquet(SRC)
t_end = pd.to_datetime(xyz.ts.max(), unit="s")

if LOCAL_KLINES and os.path.exists(LOCAL_KLINES):
    local = pd.read_parquet(LOCAL_KLINES)["quote_volume"]
    start = local.index[-1] + pd.Timedelta(minutes=1)
    extra = fetch(int(start.timestamp() * 1000), int(t_end.timestamp() * 1000))
    btc = pd.concat([local, extra])
else:
    t_start = pd.to_datetime(xyz.ts.min(), unit="s") - pd.Timedelta(hours=2)    # the first row needs the 60 bars before it
    btc = fetch(int(t_start.timestamp() * 1000), int(t_end.timestamp() * 1000))
btc = btc[~btc.index.duplicated()].sort_index()
print("BTC bars:", btc.index.min(), "->", btc.index.max(), len(btc))

# Sum of the 60 bars with open time in [ts-1h, ts): rolling(60) at bar ts-1m, looked up at ts
roll = btc.rolling(60).sum()
roll.index = roll.index + pd.Timedelta(minutes=1)          # value known once bar ts-1m has closed
ts_idx = pd.to_datetime(xyz.ts, unit="s")
xyz["btc_vol_1h"] = roll.reindex(ts_idx).to_numpy()

print("rows with btc_vol_1h:", xyz.btc_vol_1h.notna().sum(), "of", len(xyz))
xyz.to_parquet(OUT)
print("wrote", OUT)

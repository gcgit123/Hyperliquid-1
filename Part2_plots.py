"""
Part 2: simulated Ornstein-Uhlenbeck illustrations (no market data needed).
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def generate_OU() -> np.ndarray:
    rng = np.random.default_rng(3)
    kappa = 0.005
    n = 10000
    sigma = 0.1
    mu = 0
    x = np.zeros(n)
    for t in range(n - 1):
        x[t+1] = x[t] + kappa * (mu - x[t]) + sigma * rng.standard_normal()
    return x

OU = generate_OU()

def plot_OU(ou):
    stdev = ou.std()
    fig, ax = plt.subplots(figsize=(12, 4), layout="constrained")
    ax.plot(ou)
    ax.set_xlabel("Time (t)")
    ax.set_ylabel("x")
    ax.set_title("Ornstein-Uhlenbeck Process\nx_t+1 = x_t + k * (mu - x_t) + sigma*e_t")
    ax.axhspan(-2 * stdev, 2 * stdev, color="green", alpha=0.12)    # shaded band is +-2 sigma
    ax.axhline(0, color="green");ax.axhline(2 * stdev, color="green",  ls="--"); ax.axhline(-2 * stdev, color="green",  ls="--")
    fig.savefig("images/MR_ideal.png", dpi=200)


def plot_OU_drift(png:bool = True):
    # a random walk (the drifting "fair" level) plus the OU process
    n = 10000
    rng = np.random.default_rng(7)
    fair = np.cumsum(0.08 * rng.standard_normal(n))
    x = np.zeros(n)
    for t in range(len(x)):
        x[t] = fair[t] + OU[t]

    full_mean = np.array([np.mean(x)]*n)
    rolling_mean = pd.Series(x).rolling(500).mean()
    s_rolling_mean = pd.Series(x).rolling(20).mean()

    if png:
        fig, ax = plt.subplots(figsize=(12, 4), layout="constrained")

        ax.plot(x, label="x (OU + drift)")
        ax.plot(rolling_mean, label="500-bar rolling mean", color="orange")
        ax.plot(s_rolling_mean, label = "20 bar rolling mean", color = "red", alpha = 0.4)
        ax.plot(full_mean, color="green", label="long-run mean")
        ax.legend()
        ax.set_xlabel("Time (t)")
        ax.set_ylabel("x")
        ax.set_title("OU with a drift\n")

        fig.savefig("images/long_term_trend.png", dpi=200)
    return x


def OU_drift_res(x):
    fig, axes = plt.subplots(3, 1, figsize=(12, 9), sharex=True, layout="constrained")
    for ax, window, c, note in zip(axes.flat, [20, 500, 3000], ["red", "green", "red"],
                                   ["too short", "good", "too long"]):
        local_mean = pd.Series(x).rolling(window).mean()
        resid = x - local_mean

        ax.plot(resid, color = c)
        ax.axhline(0, color="grey", lw=0.8)
        ax.set_title(f"window = {window} bars: {note}")
        ax.set_ylabel("residual (x - rolling mean)")

    ax.set_xlabel("Time (t)")
    fig.savefig("images/resid_comp.png", dpi=200)


if __name__ == "__main__":
    plot_OU(OU)
    x = plot_OU_drift()
    OU_drift_res(x)

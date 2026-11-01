"""EDA: run `python eda.py`. Plots go to figures/ - use them in YOUR report, and write the
interpretation yourself."""
import os
import matplotlib.pyplot as plt
import seaborn as sns
from data_utils import load, build_features, INDEX_TICKER

os.makedirs("figures", exist_ok=True)
df = load()
idx = df[df.ticker == INDEX_TICKER].set_index("price_date")
X = build_features(df)

print(df.info()); print(df.describe()); print(df.isna().sum())
print("Skew/kurtosis of daily return:", X["ret"].skew(), X["ret"].kurt())

idx["close"].plot(figsize=(10, 4), title="Bank Nifty close"); plt.savefig("figures/01_price.png"); plt.close()
X["ret"].hist(bins=80, figsize=(8, 4)); plt.title("Daily return (%)"); plt.savefig("figures/02_ret_hist.png"); plt.close()
X["vol20"].plot(figsize=(10, 4), title="20-day rolling volatility"); plt.savefig("figures/03_vol.png"); plt.close()
plt.figure(figsize=(14, 11)); sns.heatmap(X.corr(), cmap="coolwarm", center=0)
plt.savefig("figures/04_corr.png", bbox_inches="tight"); plt.close()
X.groupby("dow")["target"].mean().plot.bar(title="Avg next-day return by weekday of today")
plt.savefig("figures/05_dow.png"); plt.close()
sm = sm = X["target"].autocorr(1)
print("Autocorr of return lag-1:", sm)
print("Features most correlated with target:\n", X.corr()["target"].sort_values().drop("target"))

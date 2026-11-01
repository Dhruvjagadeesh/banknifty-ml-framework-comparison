"""Data download + feature engineering for Bank Nifty next-day return prediction."""
import os
import numpy as np
import pandas as pd
import yfinance as yf

INDEX_TICKER = "^NSEBANK"
# Nifty Bank constituents (14 banks, as listed on the NSE index-tracker page in the brief)
CONSTITUENTS = {
    "HDFCBANK.NS": "HDFC Bank", "ICICIBANK.NS": "ICICI Bank", "SBIN.NS": "State Bank of India",
    "KOTAKBANK.NS": "Kotak Mahindra Bank", "AXISBANK.NS": "Axis Bank",
    "INDUSINDBK.NS": "IndusInd Bank", "BANKBARODA.NS": "Bank of Baroda",
    "PNB.NS": "Punjab National Bank", "FEDERALBNK.NS": "Federal Bank",
    "IDFCFIRSTB.NS": "IDFC First Bank", "AUBANK.NS": "AU Small Finance Bank",
    "CANBK.NS": "Canara Bank", "UNIONBANK.NS": "Union Bank of India",
    "YESBANK.NS": "Yes Bank",
}
DATA_DIR = "data"


def download(start="2015-01-01", end=None):
    """Download index + constituents; save in the schema given in the brief."""
    os.makedirs(DATA_DIR, exist_ok=True)
    frames = []
    names = dict(CONSTITUENTS)
    names[INDEX_TICKER] = "Nifty Bank"
    for tkr, name in names.items():
        h = yf.Ticker(tkr).history(start=start, end=end, auto_adjust=False)
        if h.empty:
            print("No data for", tkr)
            continue
        h = h.reset_index().rename(columns={"Date": "price_date", "Open": "open", "High": "high",
                                            "Low": "low", "Close": "close", "Volume": "volume",
                                            "Dividends": "dividends"})
        h["price_date"] = pd.to_datetime(h["price_date"]).dt.tz_localize(None).dt.normalize()
        h["ticker"] = tkr
        h["symbol"] = tkr.replace(".NS", "").replace("^", "")
        h["stock"] = name
        frames.append(h[["symbol", "stock", "ticker", "price_date", "open", "high", "low",
                         "close", "volume", "dividends"]])
    df = pd.concat(frames, ignore_index=True)
    df.to_csv(f"{DATA_DIR}/raw_prices.csv", index=False)
    return df


def load():
    path = f"{DATA_DIR}/raw_prices.csv"
    if not os.path.exists(path):
        return download()
    return pd.read_csv(path, parse_dates=["price_date"])


def rsi(s, n=14):
    d = s.diff()
    up = d.clip(lower=0).rolling(n).mean()
    dn = (-d.clip(upper=0)).rolling(n).mean()
    return 100 - 100 / (1 + up / dn)


def build_features(df, mode="next_day"):
    """mode='same_day': constituents' returns today -> Bank Nifty return today (decomposition).
    mode='next_day': info up to today -> Bank Nifty return tomorrow (true forecast)."""
    idx = df[df.ticker == INDEX_TICKER].set_index("price_date").sort_index()
    cons = df[df.ticker != INDEX_TICKER]
    if mode == "same_day":
        cr = cons.pivot(index="price_date", columns="symbol", values="close").pct_change() * 100
        cr = cr.reindex(idx.index).fillna(0)   # 0 return before a bank was listed
        cr = cr.loc["2019-01-01":]             # skip years with missing constituents
        X = cr.copy()
        X["breadth"] = (cr > 0).mean(axis=1)
        X["dispersion"] = cr.std(axis=1)
        X["target"] = (idx["close"].pct_change() * 100).reindex(X.index)
        return X.replace([np.inf, -np.inf], np.nan).dropna()

    X = pd.DataFrame(index=idx.index)
    r = idx["close"].pct_change() * 100
    X["ret"] = r
    for k in range(1, 6):
        X[f"ret_lag{k}"] = r.shift(k)
    for w in (5, 10, 20):
        X[f"ret_mean{w}"] = r.rolling(w).mean()
        X[f"vol{w}"] = r.rolling(w).std()
    X["rsi14"] = rsi(idx["close"])
    ema12, ema26 = idx["close"].ewm(span=12).mean(), idx["close"].ewm(span=26).mean()
    X["macd"] = (ema12 - ema26) / idx["close"] * 100
    X["hl_range"] = (idx["high"] - idx["low"]) / idx["close"] * 100
    X["gap"] = (idx["open"] / idx["close"].shift(1) - 1) * 100
    X["dist_ma50"] = (idx["close"] / idx["close"].rolling(50).mean() - 1) * 100
    X["dow"] = idx.index.dayofweek

    # --- constituent-level (innovative) features: breadth, dispersion, heavyweights ---
    cr = cons.pivot(index="price_date", columns="symbol", values="close").pct_change() * 100
    cv = cons.pivot(index="price_date", columns="symbol", values="volume")
    cr = cr.reindex(X.index)
    X["breadth"] = (cr > 0).mean(axis=1)
    X["dispersion"] = cr.std(axis=1)
    X["pvt_mean_ret"] = cr.mean(axis=1)
    X["pvt_vol_surge"] = (cv / cv.rolling(20).mean()).reindex(X.index).mean(axis=1)
    for s in ("HDFCBANK", "ICICIBANK", "SBIN"):
        if s in cr:
            X[f"{s}_ret"] = cr[s]
    X["target"] = r.shift(-1)          # next-day return
    X = X.replace([np.inf, -np.inf], np.nan).dropna()
    return X


def split(X, train=0.70, val=0.15):
    """Chronological split (never shuffle time series)."""
    n = len(X)
    a, b = int(n * train), int(n * (train + val))
    return X.iloc[:a], X.iloc[a:b], X.iloc[b:]

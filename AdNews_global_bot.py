"""Four-market research bot: train, evaluate, predict, and paper-log. No orders."""
import argparse
import json
from pathlib import Path
from datetime import datetime, timezone
import joblib
import numpy as np
import pandas as pd
import yfinance as yf
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, balanced_accuracy_score, roc_auc_score
from xgboost import XGBClassifier
from news import collect_news  # Fetches timestamped global and asset-related news headlines.

ASSETS = {"nifty": "^NSEI", "sensex": "^BSESN", "wti": "CL=F", "natural_gas": "NG=F"}
FEATURES = ["ret1", "ret2", "ret3", "ret6", "range", "body", "ema20_gap", "ema64_gap", "rsi", "atr_pct", "volatility", "hour_sin", "hour_cos"]
ROOT = Path(__file__).resolve().parent
MODELS = ROOT / "models"
LOG = ROOT / "paper_predictions.csv"
PERIOD = "60d"
INTERVAL = "15m"


def download(symbol):
    # Download once; no live exchange feed or guarantee of timely prices.
    data = yf.download(symbol, period=PERIOD, interval=INTERVAL, auto_adjust=False, progress=False, threads=False)
    if data.empty:
        raise ValueError(f"Yahoo returned no data for {symbol}")
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)
    data = data.sort_index().dropna(subset=["Open", "High", "Low", "Close"]).copy()
    # Yahoo timestamps mark candle starts; exclude a potentially unfinished candle.
    now = pd.Timestamp.now(tz="UTC")
    timestamps = pd.to_datetime(data.index, utc=True)
    data = data.loc[timestamps + pd.Timedelta(minutes=15) <= now].copy()
    if len(data) < 300:
        raise ValueError(f"Only {len(data)} completed candles; need at least 300")
    return data


def features(data):
    # Every feature uses current or past candles only, never a future candle.
    d = data.copy()
    close = d["Close"].astype(float)
    d["ret1"] = close.pct_change(1)
    d["ret2"] = close.pct_change(2)
    d["ret3"] = close.pct_change(3)
    d["ret6"] = close.pct_change(6)
    d["range"] = (d["High"] - d["Low"]) / close
    d["body"] = (d["Close"] - d["Open"]) / close
    d["ema20_gap"] = close / close.ewm(span=20, adjust=False).mean() - 1
    d["ema64_gap"] = close / close.ewm(span=64, adjust=False).mean() - 1
    change = close.diff()
    up = change.clip(lower=0).ewm(alpha=1/14, adjust=False).mean()
    down = (-change.clip(upper=0)).ewm(alpha=1/14, adjust=False).mean()
    d["rsi"] = 100 * up / (up + down).replace(0, np.nan)
    previous = close.shift(1)
    tr = pd.concat([d["High"]-d["Low"], (d["High"]-previous).abs(), (d["Low"]-previous).abs()], axis=1).max(axis=1)
    d["atr_pct"] = tr.rolling(14).mean() / close
    d["volatility"] = d["ret1"].rolling(20).std()
    hours = pd.to_datetime(d.index, utc=True).hour + pd.to_datetime(d.index, utc=True).minute / 60
    d["hour_sin"] = np.sin(2*np.pi*hours/24)
    d["hour_cos"] = np.cos(2*np.pi*hours/24)
    # Label: is NEXT completed candle's close higher than THIS candle's close?
    next_close = close.shift(-1)
    d["label"] = (next_close > close).astype(float)
    d.loc[next_close.isna(), "label"] = np.nan
    return d.replace([np.inf, -np.inf], np.nan).dropna(subset=FEATURES)


def candidates():
    # Three independent algorithms, all trained on exactly the same history.
    return {
        "logistic": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, random_state=42)),
        "random_forest": RandomForestClassifier(n_estimators=150, max_depth=5, min_samples_leaf=10, random_state=42, n_jobs=2),
        "xgboost": XGBClassifier(n_estimators=150, max_depth=3, learning_rate=0.04, subsample=0.8, colsample_bytree=0.8, eval_metric="logloss", random_state=42, n_jobs=2),
    }


def score(y, probability):
    predicted = (probability >= 0.5).astype(int)
    return {"accuracy": round(float(accuracy_score(y, predicted)), 4),
            "balanced_accuracy": round(float(balanced_accuracy_score(y, predicted)), 4),
            "auc": round(float(roc_auc_score(y, probability)), 4) if len(np.unique(y)) == 2 else None}


def train(asset):
    d = features(download(ASSETS[asset]))
    labeled = d.dropna(subset=["label"])
    n = len(labeled)
    a, b = int(n * 0.6), int(n * 0.8)
    if a < 100 or b-a < 40 or n-b < 40:
        raise ValueError("Not enough samples for train/validation/test")
    # Purge the last label before each boundary to avoid crossing into the next period.
    train = labeled.iloc[:a-1]
    validation = labeled.iloc[a:b-1]
    test = labeled.iloc[b:]
    xtr, ytr = train[FEATURES], train["label"].astype(int)
    xva, yva = validation[FEATURES], validation["label"].astype(int)
    xte, yte = test[FEATURES], test["label"].astype(int)
    if len(np.unique(ytr)) < 2:
        raise ValueError("Training data contains only one direction")
    print(f"\n{asset.upper()}: train={len(train)}, validation={len(validation)}, test={len(test)}")
    print(f"Test majority-class baseline: {max(yte.mean(), 1-yte.mean()):.3f}")
    results = []
    for name, model in candidates().items():
        model.fit(xtr, ytr)
        vp = model.predict_proba(xva)[:, 1]
        vscore = score(yva, vp)
        results.append((vscore["balanced_accuracy"], name, model, vscore))
        print(f"{name} validation: {vscore}")
    # Select on validation only. Test is NOT used for choosing the winner.
    _, chosen, model, validation_metrics = max(results, key=lambda x: x[0])
    probabilities = model.predict_proba(xte)[:, 1]
    metrics = score(yte, probabilities)
    # Selective accuracy is calculated only on high-score examples.
    selected = (probabilities >= 0.90) | (probabilities <= 0.10)
    selective_n = int(selected.sum())
    selective_correct = ((probabilities[selected] >= 0.5).astype(int) == yte.to_numpy()[selected]).sum()
    selective_accuracy = float(selective_correct/selective_n) if selective_n else None
    print(f"CHOSEN: {chosen} | untouched TEST: {metrics}")
    print(f"Selective test: {selective_n}/{len(test)} signals, accuracy={selective_accuracy}; 0.90 is a score threshold, NOT proven confidence")
    MODELS.mkdir(exist_ok=True)
    # Save the exact evaluated model. Do not silently retrain it on test data.
    joblib.dump({"model": model, "name": chosen, "features": FEATURES, "symbol": ASSETS[asset],
                 "validation": validation_metrics, "test": metrics, "test_count": len(test),
                 "selective_count": selective_n, "selective_accuracy": selective_accuracy}, MODELS / f"{asset}.joblib")
    print(f"Saved {MODELS / (asset + '.joblib')}")


def predict(asset):
    path = MODELS / f"{asset}.joblib"
    if not path.exists():
        raise ValueError(f"No trained model for {asset}. Run: python3 bot.py train --asset {asset}")
    saved = joblib.load(path)  # Only load models created by you; joblib is not safe for untrusted files.
    d = features(download(ASSETS[asset]))
    last = d.iloc[-1]
    p = float(saved["model"].predict_proba(d[FEATURES].iloc[-1:])[0, 1])
    # News is collected at prediction time; the historical ML model is still price-trained.
    news = collect_news(asset, hours=24)
    raw_signal = "UP" if p >= 0.90 else "DOWN" if p <= 0.10 else "WAIT"
    # Fail closed when news coverage is insufficient. Headline tone alone is not a price predictor.
    news_ready = news["asset_headlines"] >= 2 and news["global_headlines"] >= 2
    signal = raw_signal if news_ready else "WAIT"
    reason = "price_model_and_news_available" if news_ready else "WAIT: insufficient fresh timestamped news"
    timestamp = str(d.index[-1])
    record = {"asset": asset, "symbol": ASSETS[asset], "candle_time": timestamp,
              "prediction_logged_utc": datetime.now(timezone.utc).isoformat(),
              "close": round(float(last["Close"]), 5), "up_score": round(p, 5),
              "signal": signal, "news_headlines": len(news["articles"]),
              "asset_news_tone": news["asset_tone"], "global_news_tone": news["global_tone"],
              "news_reason": reason, "actual_next_close": "", "correct": ""}
    print(json.dumps(record, indent=2))
    print("Recent headlines (tone is descriptive, not a trading signal):")
    for item in news["articles"][:8]:
        print(f"  [{item['published_utc']}] {item['headline']} | tone={item['sentiment']}")
    if news["errors"]:
        print(f"News feeds unavailable: {len(news['errors'])}; check connectivity")
    # Prevent duplicates when rerunning within the same 15-minute candle.
    old = pd.read_csv(LOG, dtype=str).fillna("") if LOG.exists() else pd.DataFrame()
    if not old.empty and ((old["asset"] == asset) & (old["candle_time"] == timestamp)).any():
        print("Already logged this candle; no duplicate created")
        return
    pd.DataFrame([record]).to_csv(LOG, mode="a", header=not LOG.exists(), index=False)
    print(f"Paper prediction saved to {LOG}")


def check(asset):
    if not LOG.exists():
        print("No paper predictions yet")
        return
    records = pd.read_csv(LOG, dtype=str).fillna("")
    d = download(ASSETS[asset])
    # Match exact candle timestamps and evaluate only once the next candle has completed.
    lookup = {str(t): i for i, t in enumerate(d.index)}
    for i, row in records.iterrows():
        if row["asset"] != asset or row["actual_next_close"]:
            continue
        pos = lookup.get(row["candle_time"])
        if pos is None or pos + 1 >= len(d):
            continue
        next_close = float(d["Close"].iloc[pos+1])
        records.at[i, "actual_next_close"] = str(round(next_close, 5))
        if row["signal"] != "WAIT":
            actual_up = next_close > float(row["close"])
            records.at[i, "correct"] = str((row["signal"] == "UP") == actual_up)
    records.to_csv(LOG, index=False)
    completed = records[(records["asset"] == asset) & (records["correct"].isin(["True", "False"]))]
    wins = int((completed["correct"] == "True").sum())
    print(f"{asset}: {wins}/{len(completed)} completed directional paper signals correct")
    print("WAIT records do not count as trades. No P&L, options, or brokerage fees modeled.")


def main():
    parser = argparse.ArgumentParser(description="Four-market AI research and paper-monitoring bot")
    parser.add_argument("command", choices=["train", "predict", "check"])
    parser.add_argument("--asset", choices=["all", *ASSETS], default="all")
    args = parser.parse_args()
    for asset in (ASSETS if args.asset == "all" else [args.asset]):
        try:
            {"train": train, "predict": predict, "check": check}[args.command](asset)
        except Exception as exc:
            print(f"ERROR for {asset}: {exc}")

if __name__ == "__main__":
    main()

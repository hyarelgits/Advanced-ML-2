News-aware four-market AI research bot
What is included
NIFTY 50 (`^NSEI`), SENSEX (`^BSESN`), WTI futures (`CL=F`), US natural gas futures (`NG=F`), not MCX contracts.
Yahoo Finance 15-minute price candles and 13 technical features.
Three ML candidates per market: XGBoost, Random Forest, Logistic Regression. Best model chosen on validation balanced accuracy, evaluated on untouched chronological test data.
Google News RSS headlines for each asset plus US, European, Asian markets, oil, gas and economic news. VADER calculates headline tone, not price impact. News availability is required to release a high-score directional signal. If feeds fail or are too sparse, signal = WAIT.
Saved paper predictions and later direction checks.
Honest scope
This is a news-aware decision filter, NOT a historically trained news+price prediction model. Historical news archives with trustworthy publication and receipt timestamps are needed before news sentiment can be trained and its incremental accuracy measured. No guaranteed 90% accuracy, no live broker feed, no actual trade execution, no options P&L. A 0.90 model score is NOT a verified 90% chance of success. The news headline tone is logged as context and does not mechanically change UP into DOWN.
Ubuntu installation (terminal commands)
Download `news_aware_four_market_bot.zip` to Ubuntu home folder.
Run:
```bash
sudo apt update
sudo apt install -y python3 python3-venv python3-pip unzip
cd ~
unzip -o news_aware_four_market_bot.zip
cd news_market_ai_project
python3 -m venv venv
source venv/bin/activate
python3 -m pip install --upgrade pip
python3 -m pip install -r requirements.txt
```
Use Python 3.10+ and an internet connection. The package installation may take several minutes.
Train models
```bash
python3 bot.py train --asset all
```
For only WTI: `python3 bot.py train --asset wti`. Each market needs a saved model before prediction. Model files appear in `models/`.
Run news-aware prediction
```bash
python3 bot.py predict --asset all
```
This downloads fresh price candles and timestamped headlines. Shows the headline tone and recent headlines, returns UP, DOWN or WAIT, and writes `paper_predictions.csv`. No trade is placed.
Evaluate paper predictions after subsequent completed candles
```bash
python3 bot.py check --asset all
```
Counts correct UP/DOWN direction calls, not profitable trades. WAIT does not count as a trade. For WTI alone, use `--asset wti`.
What to inspect
Validation balanced accuracy chooses the model; untouched test accuracy/AUC estimates directional performance.
Majority-class baseline shows whether the model beats a naive prediction.
Selective test count is essential: 90% on a tiny number of examples is not reliable.



Adaptive scalping paper-test add-on
This project includes the previous news-aware `bot.py` and `news.py`, plus new `scalper.py`.
What it actually does
Four instruments: NIFTY, SENSEX, WTI futures, US natural gas futures.
The price ML model still predicts next-candle direction. The scalping overlay is a rule-based experiment, NOT a separately trained target-hit model.
Requires price alignment with EMA20 and EMA64, RSI confirmation, a directional model score and sufficient fresh headlines.
Proposes a paper entry at the last completed 15-minute candle close, with target 1.5 ATR and stop 1 ATR. Those are experimental settings, not validated optimal targets.
WAIT if criteria are not met. Logs one record per instrument per candle in `scalping_paper.csv`.
Later checks whether target was reached before stop within 8 candles. When both touch within the same candle, conservatively counts stop first. Timeout is not a win.
No broker orders, options premiums, real-time quotes, fees, slippage, guaranteed accuracy, or automatic 1–3 trades/day cap. News tone is shown for context, not fed into the trained price model.
Ubuntu: installation
Download `adaptive_scalping_paper_bot.zip` into your Ubuntu home directory.
```bash
sudo apt update
sudo apt install -y python3 python3-venv python3-pip unzip
cd ~
unzip -o adaptive_scalping_paper_bot.zip
cd adaptive_scalper_project
python3 -m venv venv
source venv/bin/activate
python3 -m pip install --upgrade pip
python3 -m pip install -r requirements.txt
```
First train the four existing price models
```bash
python3 bot.py train --asset all
```
Run scalping paper decisions
```bash
python3 scalper.py predict --asset all
```
Or just NIFTY:
```bash
python3 scalper.py predict --asset nifty
```
After 8 subsequent completed candles, check results
```bash
python3 scalper.py check --asset all
```
Important limitations
The `scalper.py` decision engine has NOT been backtested on untouched historical scalping setups. Do not interpret the old next-candle test accuracy as the win rate of this strategy.
Yahoo prices can be delayed; paper entry at the last close may not be executable at that price. News feeds may be incomplete.
The target/stop values are in each instrument's native price units, not uniformly 50 NIFTY points.
A next step is to build a separately trained triple-barrier target-before-stop model with proper walk-forward validation, execution costs and a daily risk budget.
News feeds can fail, have stale/duplicate headlines, or use ambiguous language. VADER is not finance-specific.
This program does not automatically retrain or run continuously. Re-run prediction at the times you want to monitor.
Troubleshooting
`ModuleNotFoundError`: activate venv and install requirements.
`Yahoo returned no data`: check internet, market symbol, intraday history restrictions.
`WAIT: insufficient fresh timestamped news`: news RSS feeds unavailable or too few articles in the last 24 hours. No artificial news is generated.
Do not run `bot.py` from your old `nifty-ai-bot` folder; use `news_market_ai_project`.

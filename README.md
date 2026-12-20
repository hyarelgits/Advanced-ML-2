Four-market AI research bot (Ubuntu)
What it does
Four separate instruments: NIFTY 50 (`^NSEI`), SENSEX (`^BSESN`), WTI crude futures (`CL=F`), natural gas futures (`NG=F`). These are Yahoo symbols, not MCX contracts.
Trains three candidate models per instrument: logistic regression, random forest, XGBoost. Saves the one with the best validation balanced accuracy.
Uses 60% training, 20% validation, 20% untouched test (chronological). Prints test accuracy, balanced accuracy, AUC, baseline, selective accuracy and signal count.
Predicts next 15-minute candle direction, records UP/DOWN/WAIT and checks results later.
No trading orders, option prices, stop-loss, target, P&L, or 90% guarantee. Scores above 0.90 are NOT necessarily 90% probabilities. This is a research baseline, not a production trading system.
News, cross-market signals, institutional flows and economic calendars are not included in this first executable version: reliable timestamped historical datasets and licenses are needed to train and backtest them without look-ahead bias.
1. Prerequisites: run in Ubuntu terminal (not Python prompt)
```bash
sudo apt update
sudo apt install -y python3 python3-venv python3-pip unzip
python3 --version
```
Python 3.10 or newer recommended. Allow several GB free disk space and internet access.
2. Unzip and activate isolated environment
Copy `four_market_ai_bot.zip` into your Ubuntu home directory (e.g. via browser download or VM shared folder), then:
```bash
cd ~
unzip -o four_market_ai_bot.zip
cd market_ai_project
python3 -m venv venv
source venv/bin/activate
python3 -m pip install --upgrade pip
python3 -m pip install -r requirements.txt
```
3. Train all four markets (internet required)
```bash
python3 bot.py train --asset all
```
This trains up to 12 candidate models (3 per asset), selects 1 per asset, and saves four model files under `models/`. Runtime depends on VM CPU and data availability. Yahoo may return empty or restricted intraday history for a symbol; the bot reports that error instead of inventing data.
4. Generate paper predictions
```bash
python3 bot.py predict --asset all
```
Predictions go to `paper_predictions.csv`. Repeating during the same candle does not add a duplicate. If a model scores between 0.10 and 0.90, it outputs WAIT.
5. Later, check whether recorded directions were correct
```bash
python3 bot.py check --asset all
```
A completed next candle must exist and remain in Yahoo's download window. Correctness is directional, NOT profitable-trade accuracy. Missing history leaves old records unresolved.
6. Test just one instrument
```bash
python3 bot.py train --asset nifty
python3 bot.py predict --asset nifty
python3 bot.py check --asset nifty
```
Other names: `sensex`, `wti`, `natural_gas`.
7. Optional: schedule once every 15 minutes
First verify manual commands work. Then run `crontab -e` and add (replace `YOUR_USERNAME` with your Ubuntu account):
```cron
*/15 * * * * cd /home/YOUR_USERNAME/market_ai_project && /home/YOUR_USERNAME/market_ai_project/venv/bin/python bot.py predict --asset all >> bot.log 2>&1
5,20,35,50 * * * * cd /home/YOUR_USERNAME/market_ai_project && /home/YOUR_USERNAME/market_ai_project/venv/bin/python bot.py check --asset all >> bot.log 2>&1
```
This is only a convenience; Yahoo delays and exchange schedules vary. For root at `/root/market_ai_project`, use that full path instead. The current system retrains only when you run `train`, not on every prediction.
Reading accuracy
`test accuracy`: correct UP/DOWN classifications over all test candles.
`baseline`: always predicting the majority class in the test window.
`selective test`: accuracy and count only when model output >=0.90 or <=0.10; 0 signals means no evidence.
`paper_predictions.csv`: records future checks, not retrospective backtest trades.
Do not choose a model or threshold using the test set repeatedly; that contaminates the evaluation. Validate on new unseen dates and use walk-forward studies before claiming an edge.
Troubleshooting
`No module named ...`: activate `venv`, then `python3 -m pip install -r requirements.txt`.
`No candles`: check internet, Yahoo data availability and symbol; futures may have different sessions.
`Only N completed candles`: Yahoo returned too little usable data.
`No trained model`: run `train` for that asset first.
Keep your original `~/nifty-ai-bot` folder untouched; this is a separate project.

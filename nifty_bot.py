# NIFTY 50 AI BOT - Educational research and paper-trading example.
# Install dependencies: python3 -m pip install yfinance pandas numpy scikit-learn xgboost torch
import random  # Controls Python random initialization.
import numpy as np  # Performs numerical calculations.
import pandas as pd  # Stores candle data in tables.
import yfinance as yf  # Downloads historical Yahoo Finance candles.
import torch  # Runs the deep learning model.
from torch import nn  # Provides neural network layers.
from sklearn.preprocessing import MinMaxScaler  # Scales features using training data.
from sklearn.metrics import accuracy_score, precision_score, recall_score, roc_auc_score  # Evaluates models.
import xgboost as xgb  # Trains the gradient-boosted tree model.

SYMBOL = "^NSEI"  # Yahoo Finance symbol for NIFTY 50.
SEQ_LEN = 20  # Number of consecutive candles supplied to the LSTM/CNN.
EPOCHS = 20  # Maximum passes through the training data.
SEED = 42  # Makes random initialization more reproducible.
FEATURES = ["Close", "EMA64", "RSI", "Return"]  # Four model inputs per candle.
random.seed(SEED)  # Seeds Python's random generator.
np.random.seed(SEED)  # Seeds NumPy's random generator.
torch.manual_seed(SEED)  # Seeds PyTorch's random generator.

# STEP A: Download the most recently available 15-minute candles.
def get_data():  # Returns a DataFrame of historical OHLCV candles.
    df = yf.download(SYMBOL, period="60d", interval="15m", auto_adjust=False, progress=False)  # Requests data once.
    if df.empty:  # Checks whether Yahoo Finance returned any candles.
        raise RuntimeError("No candles downloaded; check connection, symbol, or Yahoo intraday limits.")  # Stops safely.
    if isinstance(df.columns, pd.MultiIndex):  # Checks whether Yahoo returned nested column labels.
        df.columns = df.columns.get_level_values(0)  # Keeps the OHLCV column names.
    required = ["Open", "High", "Low", "Close"]  # Columns needed for indicators.
    if not set(required).issubset(df.columns):  # Checks that all required columns exist.
        raise RuntimeError(f"Missing market-data columns: {set(required) - set(df.columns)}")  # Reports missing fields.
    return df.sort_index().dropna(subset=required).copy()  # Sorts candles and removes incomplete rows.

# STEP B: Create indicators without looking ahead into future prices.
def make_features(df):  # Adds indicators and next-candle training labels.
    df = df.copy()  # Avoids modifying the downloaded DataFrame.
    df["EMA64"] = df["Close"].ewm(span=64, adjust=False).mean()  # Calculates a 64-candle exponential average.
    change = df["Close"].diff()  # Calculates close-to-close price changes.
    gain = change.clip(lower=0)  # Keeps only positive price changes.
    loss = -change.clip(upper=0)  # Converts negative changes to positive losses.
    avg_gain = gain.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()  # Smooths gains over 14 periods.
    avg_loss = loss.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()  # Smooths losses over 14 periods.
    rs = avg_gain / avg_loss.replace(0, np.nan)  # Computes relative strength without dividing by zero.
    df["RSI"] = (100 - 100 / (1 + rs)).fillna(50)  # Converts strength to an RSI between 0 and 100.
    df["Return"] = df["Close"].pct_change()  # Calculates fractional change from the previous candle.
    previous_close = df["Close"].shift(1)  # Gets the previous candle's close.
    true_range = pd.concat([(df["High"] - df["Low"]), (df["High"] - previous_close).abs(), (df["Low"] - previous_close).abs()], axis=1).max(axis=1)  # Measures each candle's true range.
    df["ATR"] = true_range.rolling(14, min_periods=14).mean()  # Calculates a 14-candle volatility measure.
    next_close = df["Close"].shift(-1)  # Gets the next candle close for historical labels only.
    df["Target"] = (next_close > df["Close"]).astype(float)  # Labels a higher next close as 1, otherwise 0.
    df.loc[next_close.isna(), "Target"] = np.nan  # Keeps the latest unknown future label missing.
    df = df.replace([np.inf, -np.inf], np.nan)  # Removes invalid numerical values.
    return df.dropna(subset=FEATURES + ["ATR"]).copy()  # Keeps usable features while preserving the latest row.

# STEP C: Define a trainable parallel LSTM and CNN model.
class RNN_CNN_Dense(nn.Module):  # Creates a PyTorch neural network.
    def __init__(self):  # Defines the model's layers.
        super().__init__()  # Initializes the parent PyTorch class.
        self.rnn = nn.LSTM(input_size=4, hidden_size=32, batch_first=True)  # Learns 32 sequence features.
        self.cnn = nn.Conv1d(in_channels=4, out_channels=16, kernel_size=3, padding=1)  # Learns 16 local patterns.
        self.dense = nn.Sequential(nn.Linear(48, 32), nn.ReLU(), nn.Linear(32, 1))  # Combines 32+16 features into one logit.

    def forward(self, x):  # Defines how a batch moves through the network.
        rnn_out, _ = self.rnn(x)  # Processes each 20-candle sequence with LSTM.
        rnn_last = rnn_out[:, -1, :]  # Selects the final LSTM state (32 values).
        x_cnn = x.permute(0, 2, 1)  # Changes shape to (batch, features, candles) for Conv1d.
        cnn_out = self.cnn(x_cnn).mean(dim=2)  # Averages CNN patterns across candles (16 values).
        combined = torch.cat([rnn_last, cnn_out], dim=1)  # Joins both branches into 48 values.
        return self.dense(combined).squeeze(1)  # Returns one raw classification logit per sample.

# STEP D: Train, evaluate, and predict without using future labels.
def predict_next():  # Runs the entire workflow once.
    df = make_features(get_data())  # Downloads candles and creates indicators.
    if len(df) < 250:  # Checks that enough candles exist for meaningful training.
        raise RuntimeError("Too few valid candles; need at least 250 after feature preparation.")  # Stops safely.
    values = df[FEATURES].to_numpy(dtype=np.float32)  # Extracts four input features per candle.
    labels = df["Target"].to_numpy()  # Extracts next-candle direction labels.
    last_labeled = len(df) - 2  # The latest candle has no known next-candle outcome.
    split = int((last_labeled + 1) * 0.8)  # Reserves the newest 20% of labeled history for testing.
    train_ends = np.arange(SEQ_LEN - 1, split - 1)  # Ends training examples before the split boundary.
    test_ends = np.arange(split, last_labeled + 1)  # Starts test examples after a one-candle purge gap.
    if len(train_ends) < 50 or len(test_ends) < 20:  # Checks sample counts.
        raise RuntimeError("Not enough train/test examples after chronological splitting.")  # Stops safely.
    scaler = MinMaxScaler()  # Creates a scaler with learned min/max values.
    scaler.fit(values[:split - 1])  # Fits scaling only on training-period features.
    scaled = scaler.transform(values).astype(np.float32)  # Applies the same scale to all candles.
    X_train = scaled[train_ends]  # Selects XGBoost training features.
    y_train = labels[train_ends].astype(np.int64)  # Selects XGBoost training labels.
    X_test = scaled[test_ends]  # Selects untouched chronological test features.
    y_test = labels[test_ends].astype(np.int64)  # Selects test labels for evaluation only.
    if len(np.unique(y_train)) < 2:  # Checks that both up and down classes exist.
        raise RuntimeError("Training labels contain only one class.")  # XGBoost needs two classes.

    # MODEL 1: Train XGBoost on the older historical period.
    xgb_model = xgb.XGBClassifier(n_estimators=100, max_depth=3, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, objective="binary:logistic", eval_metric="logloss", random_state=SEED, n_jobs=2)  # Configures the tree model.
    xgb_model.fit(X_train, y_train)  # Fits XGBoost using only training examples.
    xgb_test = xgb_model.predict_proba(X_test)[:, 1]  # Estimates upward probability on unseen test rows.

    # MODEL 2: Build candle sequences for the LSTM/CNN.
    train_sequences = np.stack([scaled[i - SEQ_LEN + 1:i + 1] for i in train_ends])  # Builds training windows.
    test_sequences = np.stack([scaled[i - SEQ_LEN + 1:i + 1] for i in test_ends])  # Builds test windows.
    train_tensor = torch.tensor(train_sequences, dtype=torch.float32)  # Converts training windows to tensors.
    target_tensor = torch.tensor(y_train, dtype=torch.float32)  # Converts training labels to tensors.
    dl_model = RNN_CNN_Dense()  # Creates the neural network with initialized weights.
    optimizer = torch.optim.Adam(dl_model.parameters(), lr=0.001)  # Configures gradient-based weight updates.
    loss_fn = nn.BCEWithLogitsLoss()  # Measures binary classification error from raw logits.
    dl_model.train()  # Enables neural network training mode.
    for epoch in range(EPOCHS):  # Repeats training for the configured number of epochs.
        order = torch.randperm(len(train_tensor))  # Shuffles training samples, not candle order within sequences.
        total_loss = 0.0  # Tracks average loss for this epoch.
        for batch_ids in order.split(64):  # Processes up to 64 training sequences per batch.
            optimizer.zero_grad()  # Clears gradients from the previous batch.
            logits = dl_model(train_tensor[batch_ids])  # Predicts training logits.
            loss = loss_fn(logits, target_tensor[batch_ids])  # Compares predictions with known labels.
            loss.backward()  # Computes gradients for all trainable weights.
            optimizer.step()  # Updates LSTM, CNN and Dense weights.
            total_loss += loss.item() * len(batch_ids)  # Accumulates batch-weighted loss.
        print(f"Epoch {epoch + 1:02d}/{EPOCHS} | Training loss: {total_loss / len(train_tensor):.4f}")  # Shows training progress.
    dl_model.eval()  # Switches the trained network to evaluation mode.
    with torch.no_grad():  # Disables gradients during evaluation and prediction.
        dl_test = torch.sigmoid(dl_model(torch.tensor(test_sequences, dtype=torch.float32))).numpy()  # Predicts test probabilities.
        latest_sequence = torch.tensor(scaled[-SEQ_LEN:], dtype=torch.float32).unsqueeze(0)  # Builds latest 20-candle window.
        dl_pred = float(torch.sigmoid(dl_model(latest_sequence)).item())  # Predicts next-candle upward score.
    xgb_pred = float(xgb_model.predict_proba(scaled[-1:])[0, 1])  # Predicts from latest available candle.
    ensemble_test = (xgb_test + dl_test) / 2  # Averages historical test probabilities.
    final_prob = (xgb_pred + dl_pred) / 2  # Averages the latest two model probabilities.

    # STEP E: Report out-of-sample classification metrics.
    def report(name, probs):  # Prints classification scores for one model.
        predicted = (probs >= 0.5).astype(int)  # Converts probabilities into up/down labels.
        accuracy = accuracy_score(y_test, predicted)  # Measures fraction of correct directions.
        precision = precision_score(y_test, predicted, zero_division=0)  # Measures precision of predicted up moves.
        recall = recall_score(y_test, predicted, zero_division=0)  # Measures fraction of actual up moves found.
        auc = roc_auc_score(y_test, probs) if len(np.unique(y_test)) == 2 else float("nan")  # Measures ranking quality.
        print(f"{name}: accuracy={accuracy:.3f}, precision={precision:.3f}, recall={recall:.3f}, AUC={auc:.3f}")  # Displays metrics.
    print(f"\nHistorical test samples: {len(y_test)} | Baseline accuracy: {max(np.mean(y_test), 1 - np.mean(y_test)):.3f}")  # Shows class-imbalance baseline.
    report("XGBoost", xgb_test)  # Evaluates the tree model.
    report("LSTM+CNN", dl_test)  # Evaluates the deep learning model.
    report("Ensemble", ensemble_test)  # Evaluates the combined model.

    # STEP F: Generate conservative, volatility-based paper-trading levels.
    last_price = float(df["Close"].iloc[-1])  # Reads the latest downloaded closing price.
    last_rsi = float(df["RSI"].iloc[-1])  # Reads the latest RSI indicator.
    last_ema = float(df["EMA64"].iloc[-1])  # Reads the latest 64-candle EMA.
    atr = float(df["ATR"].iloc[-1])  # Reads the latest average true range.
    result = "WAIT"  # Defaults to no trade when evidence is insufficient.
    target = None  # Keeps the target empty for WAIT signals.
    stoploss = None  # Keeps the stop-loss empty for WAIT signals.
    if final_prob >= 0.65 and xgb_pred >= 0.55 and dl_pred >= 0.55 and last_price > last_ema and 50 < last_rsi < 75:  # Requires bullish agreement and filters.
        result = "CALL"  # Signals an experimental bullish direction.
        target = last_price + 2 * atr  # Places the illustrative target two ATRs above price.
        stoploss = last_price - atr  # Places the illustrative stop one ATR below price.
    elif final_prob <= 0.35 and xgb_pred <= 0.45 and dl_pred <= 0.45 and last_price < last_ema and 25 < last_rsi < 50:  # Requires bearish agreement and filters.
        result = "SELL"  # Signals an experimental bearish direction, not an option contract.
        target = last_price - 2 * atr  # Places the illustrative target two ATRs below price.
        stoploss = last_price + atr  # Places the illustrative stop one ATR above price.
    return {  # Returns all important results for display.
        "candle_time": str(df.index[-1]),  # Identifies the latest downloaded candle.
        "price": round(last_price, 2),  # Shows the latest index level.
        "rsi": round(last_rsi, 2),  # Shows the RSI reading.
        "atr": round(atr, 2),  # Shows the volatility measure.
        "xgb_prob": round(xgb_pred, 3),  # Shows XGBoost's upward score.
        "dl_prob": round(dl_pred, 3),  # Shows the trained neural network's upward score.
        "final_prob": round(final_prob, 3),  # Shows the equal-weight ensemble score.
        "result": result,  # Shows CALL, SELL, or WAIT.
        "target": round(target, 2) if target is not None else None,  # Shows a target only for trade signals.
        "stoploss": round(stoploss, 2) if stoploss is not None else None,  # Shows a stop only for trade signals.
    }  # Ends the output dictionary.

# STEP G: Run the workflow when this Python file is executed directly.
if __name__ == "__main__":  # Prevents execution when the file is merely imported.
    try:  # Handles expected market-data or training errors cleanly.
        print("\nNIFTY 50 AI BOT - RESEARCH ONLY")  # Displays the program heading.
        print(predict_next())  # Runs the full workflow and prints the result.
    except Exception as error:  # Catches runtime failures.
        print(f"Bot error: {error}")  # Displays the exact error for troubleshooting.

"""Adaptive paper scalping overlay. Existing ML predicts next candle, NOT target-hit odds."""
import argparse
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from bot import ASSETS, FEATURES, download, features
from news import collect_news

ROOT = Path(__file__).resolve().parent
LOG = ROOT / 'scalping_paper.csv'
HORIZON = 8  # Eight 15-minute candles, at most two hours of trading candles.


def market(asset):
    # Reuse the existing, trained four-market price model and features.
    d = features(download(ASSETS[asset]))
    tr = pd.concat([(d.High-d.Low), (d.High-d.Close.shift()).abs(), (d.Low-d.Close.shift()).abs()], axis=1).max(axis=1)
    d['atr'] = tr.rolling(14).mean()
    return d.dropna(subset=['atr'])


def paper_signal(asset):
    path = ROOT / 'models' / f'{asset}.joblib'
    if not path.exists():
        raise ValueError(f'Train first: python3 bot.py train --asset {asset}')
    d = market(asset)
    row = d.iloc[-1]
    # Load the previously selected next-candle direction model.
    model = joblib.load(path)['model']  # Never load untrusted joblib files.
    up_score = float(model.predict_proba(d[FEATURES].iloc[-1:])[0, 1])
    # Use price action and trend alignment rather than price direction alone.
    ema20 = float(d.Close.ewm(span=20, adjust=False).mean().iloc[-1])
    ema64 = float(d.Close.ewm(span=64, adjust=False).mean().iloc[-1])
    rsi = float(row['rsi'])
    atr = float(row.atr)
    price = float(row.Close)
    news = collect_news(asset)
    news_ready = news['asset_headlines'] >= 2 and news['global_headlines'] >= 2
    # NEWS TONE IS CONTEXT, not a learned predictor or guaranteed directional factor.
    bullish = price > ema20 > ema64 and rsi > 52 and up_score >= 0.65
    bearish = price < ema20 < ema64 and rsi < 48 and up_score <= 0.35
    direction = 1 if bullish else -1 if bearish else 0
    # Avoid signals when volatility is abnormally high relative to price.
    if atr / price > 0.015 or not news_ready:
        direction = 0
    signal = 'PAPER_LONG' if direction == 1 else 'PAPER_SHORT' if direction == -1 else 'WAIT'
    target = price + direction*1.5*atr if direction else None
    stop = price - direction*atr if direction else None
    record = {'asset':asset,'candle_time':str(d.index[-1]),'entry':round(price,5),
              'rsi':round(rsi,2),'up_score':round(up_score,4),'atr':round(atr,5),
              'news_count':len(news['articles']),'asset_news_tone':news['asset_tone'],
              'global_news_tone':news['global_tone'],'signal':signal,
              'target':round(target,5) if target else '', 'stop':round(stop,5) if stop else '',
              'resolved':'','target_hit':''}
    print(record)
    old = pd.read_csv(LOG,dtype=str).fillna('') if LOG.exists() else pd.DataFrame()
    if not old.empty and ((old.asset==asset)&(old.candle_time==record['candle_time'])).any():
        print('Already logged this candle')
        return
    pd.DataFrame([record]).to_csv(LOG,mode='a',header=not LOG.exists(),index=False)


def check(asset):
    if not LOG.exists():
        print('No paper scalping records yet')
        return
    log = pd.read_csv(LOG,dtype=str).fillna('')
    d = market(asset)
    positions = {str(t):i for i,t in enumerate(d.index)}
    for k,row in log.iterrows():
        if row['asset']!=asset or row['signal']=='WAIT' or row['resolved']:
            continue
        i = positions.get(row['candle_time'])
        if i is None or i+HORIZON >= len(d):
            continue
        direction = 1 if row['signal']=='PAPER_LONG' else -1
        target, stop = float(row['target']), float(row['stop'])
        hit = False
        for j in range(i+1,i+HORIZON+1):
            high,low = float(d.High.iloc[j]),float(d.Low.iloc[j])
            take = high>=target if direction==1 else low<=target
            loss = low<=stop if direction==1 else high>=stop
            if loss:  # Conservative: if both hit within one candle, count stop first.
                break
            if take:
                hit=True
                break
        log.at[k,'resolved']='True'
        log.at[k,'target_hit']=str(hit)
    log.to_csv(LOG,index=False)
    finished=log[(log.asset==asset)&(log.resolved=='True')]
    wins=int((finished.target_hit=='True').sum())
    print(f'{asset}: target hit {wins}/{len(finished)} completed paper setups (no fees/slippage)')


def main():
    p=argparse.ArgumentParser()
    p.add_argument('command',choices=['predict','check'])
    p.add_argument('--asset',choices=['all',*ASSETS],default='all')
    args=p.parse_args()
    for asset in ASSETS if args.asset=='all' else [args.asset]:
        try:
            (paper_signal if args.command=='predict' else check)(asset)
        except Exception as error:
            print(f'{asset}: ERROR: {error}')

if __name__=='__main__':
    main()

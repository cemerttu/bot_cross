# src/ma_cross_bot.py
import argparse
import pandas as pd
import numpy as np
import os

def load_data(csv_path):
    df = pd.read_csv(csv_path, parse_dates=['timestamp'])
    df.sort_values('timestamp', inplace=True)
    df.reset_index(drop=True, inplace=True)
    return df

def add_mas(df, short=20, long=50, ma_type='ema'):
    if ma_type.lower() == 'ema':
        df['ma_short'] = df['close'].ewm(span=short, adjust=False).mean()
        df['ma_long']  = df['close'].ewm(span=long, adjust=False).mean()
    else:  # sma
        df['ma_short'] = df['close'].rolling(window=short, min_periods=1).mean()
        df['ma_long']  = df['close'].rolling(window=long, min_periods=1).mean()
    return df

def detect_crosses(df):
    # create diff and signal:  1 = golden cross, -1 = death cross, 0 = nothing
    df['ma_diff'] = df['ma_short'] - df['ma_long']
    df['ma_diff_prev'] = df['ma_diff'].shift(1)
    df['signal'] = 0
    # golden cross: prev <=0 and now >0
    mask_gold = (df['ma_diff_prev'] <= 0) & (df['ma_diff'] > 0)
    # death cross: prev >=0 and now <0
    mask_death = (df['ma_diff_prev'] >= 0) & (df['ma_diff'] < 0)
    df.loc[mask_gold, 'signal'] = 1
    df.loc[mask_death, 'signal'] = -1
    # keep only rows where signal != 0
    signals = df.loc[df['signal'] != 0, ['timestamp', 'close', 'ma_short', 'ma_long', 'signal']].copy()
    signals['signal_type'] = signals['signal'].map({1: 'golden_cross', -1: 'death_cross'})
    return df, signals

def save_signals(signals, out_path):
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    signals.to_csv(out_path, index=False)
    print(f"Saved {len(signals)} signals to {out_path}")

def summary(signals):
    n_gold = (signals['signal'] == 1).sum()
    n_death = (signals['signal'] == -1).sum()
    print("Signal summary:")
    print(f"  Golden crosses: {n_gold}")
    print(f"  Death crosses : {n_death}")
    if len(signals):
        print("Latest signals:")
        print(signals.tail(5).to_string(index=False))

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--csv', default='../data/EURUSD_1min.csv', help='Path to OHLCV CSV')
    parser.add_argument('--short', type=int, default=20, help='Short MA period (default 20)')
    parser.add_argument('--long', type=int, default=50, help='Long MA period (default 50)')
    parser.add_argument('--ma-type', choices=['ema','sma'], default='ema', help='MA type (ema or sma)')
    parser.add_argument('--out', default='../data/signals.csv', help='Path to save signals CSV')
    args = parser.parse_args()

    df = load_data(args.csv)
    if df.empty:
        print("No data loaded. Check CSV path and contents.")
        return

    df = add_mas(df, short=args.short, long=args.long, ma_type=args.ma_type)
    df, signals = detect_crosses(df)
    save_signals(signals, args.out)
    summary(signals)

    # optional: save annotated price+MA for inspection
    annotated_path = os.path.join(os.path.dirname(args.out), 'annotated_prices.csv')
    df[['timestamp','open','high','low','close','ma_short','ma_long','signal']].to_csv(annotated_path, index=False)
    print(f"Annotated prices saved to {annotated_path}")

if __name__ == '__main__':
    main()

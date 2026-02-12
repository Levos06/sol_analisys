import ccxt
import pandas as pd
import time
import os

def fetch_sol_data(symbol='SOL/USDT', timeframe='1h', limit=2000):
    exchange = ccxt.binance()
    print(f"Fetching {limit} candles for {symbol} on {timeframe} timeframe...")
    
    all_ohlcv = []
    since = None
    
    # Binance limit per request is usually 500-1000. For 2000 we need multiple calls.
    target_count = limit
    while len(all_ohlcv) < target_count:
        ohlcv = exchange.fetch_ohlcv(symbol, timeframe, since=since, limit=1000)
        if not ohlcv:
            break
        all_ohlcv.extend(ohlcv)
        # update since to the last candle timestamp + 1ms
        since = ohlcv[-1][0] + 1
        print(f"Fetched {len(all_ohlcv)} candles...")
        time.sleep(exchange.rateLimit / 1000) # respect rate limit
        
    df = pd.DataFrame(all_ohlcv, columns=['timestamp', 'open', 'high', 'low', 'close', 'volume'])
    df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')
    df.set_index('timestamp', inplace=True)
    
    # Save to CSV
    filename = 'sol_data.csv'
    df.to_csv(filename)
    print(f"Data saved to {filename}")
    return df

if __name__ == "__main__":
    fetch_sol_data()

import time
import json
import pyotp
import pandas as pd
from datetime import datetime
from SmartApi.smartConnect import SmartConnect
from SmartApi.smartWebSocketV2 import SmartWebSocketV2

API_KEY = "FoUvUOFr"
CLIENT_ID = "AAAH766842"
PASSWORD = "2006"
TOTP_SECRET = "S24AN33ADNCLNG4TNM7YBI6PIQ" 

# Initialize SmartConnect Session
obj = SmartConnect(api_key=API_KEY)
try:
    totp = pyotp.TOTP(TOTP_SECRET).now()
    data = obj.generateSession(CLIENT_ID, PASSWORD, totp)
    if not data['status']:
        print("Login Failed:", data['message'])
        exit()
    auth_token = data['data']['jwtToken']
    feed_token = data['data']['feedToken']
    print("Successfully Connected to Angel One Session!")
except Exception as e:
    print("Authentication Error:", e)
    exit()

EXCHANGE_TYPE = 1  # 1 for NSE
TOKEN = "1333"     # HDFC Bank NSE token
csv_filename = f"hdfc_exact_ohlcv_{datetime.now().strftime('%Y%m%d')}.csv"

tick_buffer = []

def flush_to_ohlcv():
    global tick_buffer
    if not tick_buffer:
        return
    
    df = pd.DataFrame(tick_buffer)
    df['Timestamp'] = pd.to_datetime(df['Timestamp'])
    df.set_index('Timestamp', inplace=True)
    
    # Resample per second: Open, High, Low, Close and count the number of ticks (Activity/Volume proxy)
    ohlcv_df = df.resample('1s').agg({
        'Token': 'first',
        'LTP': ['first', 'max', 'min', 'last'],
        'Tick_Count': 'sum'  # Counting actual real-time tick packets arriving per second
    })
    
    ohlcv_df.columns = ['Token', 'Open', 'High', 'Low', 'Close', 'Volume']
    ohlcv_df.dropna(subset=['Open'], inplace=True)
    ohlcv_df.reset_index(inplace=True)
    
    file_exists = pd.io.common.file_exists(csv_filename)
    ohlcv_df.to_csv(csv_filename, mode='a', index=False, header=not file_exists)
    tick_buffer.clear()

def on_data(ws, message):
    try:
        if not isinstance(message, dict):
            return

        timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        ltp = message.get('last_traded_price', 0) / 100.0  
        
        tick_data = {
            'Timestamp': timestamp,
            'Token': message.get('token'),
            'LTP': ltp,
            'Tick_Count': 1  # Har incoming tick ko 1 count gino
        }
        
        tick_buffer.append(tick_data)
        print(f"[{timestamp}] Live Tick -> LTP: ₹{ltp}")
        
        if len(tick_buffer) >= 10:
            flush_to_ohlcv()
            
    except Exception as e:
        print("Error parsing tick:", e)

def on_open(ws):
    print("WebSocket Connected. Subscribing to HDFC Bank Ticks...")
    correlation_id = "hdfc_stream_1"
    mode = 2    # Quote mode
    token_list = [{"exchangeType": EXCHANGE_TYPE, "tokens": [TOKEN]}]
    sws.subscribe(correlation_id, mode, token_list)

def on_error(ws, error):
    print("WebSocket Error:", error)

def on_close(ws):
    print("WebSocket Connection Closed.")
    flush_to_ohlcv()

sws = SmartWebSocketV2(auth_token, API_KEY, CLIENT_ID, feed_token)
sws.on_open = on_open
sws.on_data = on_data
sws.on_error = on_error
sws.on_close = on_close

if __name__ == "__main__":
    try:
        sws.connect()
    except KeyboardInterrupt:
        print("Stopping logger and saving remaining OHLCV data...")
        flush_to_ohlcv()

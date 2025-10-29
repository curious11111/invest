# ==========================================
# VTIP vs BIL Switching Model (5-Year, Weekly)
# With ROC_12 Momentum, Updated yfinance Handling, and Backtest
# ==========================================

import pandas as pd
import yfinance as yf
import matplotlib.pyplot as plt
from pandas_datareader import data as pdr
import datetime
import warnings

warnings.simplefilter(action='ignore', category=FutureWarning)

# ------------------------------------------
# SETTINGS
# ------------------------------------------

end_date = datetime.date.today()
start_date = end_date - datetime.timedelta(weeks=52*5)
tickers = ["VTIP", "BIL"]

# ------------------------------------------
# Download price data
# ------------------------------------------
data = yf.download(tickers, start=start_date, end=end_date, progress=False, auto_adjust=True)

# Flatten MultiIndex if present
if isinstance(data.columns, pd.MultiIndex):
    data.columns = [col[1] if col[0]=="Close" else col[0] for col in data.columns]

data = data[tickers].dropna(how="all")

# Resample to weekly frequency
weekly = data.resample("W-FRI").last()

# Compute VTIP/BIL ratio
weekly["Ratio"] = weekly["VTIP"] / weekly["BIL"]

# ------------------------------------------
# Pull 5-Year Breakeven Inflation from FRED
# ------------------------------------------
try:
    breakeven = pdr.DataReader("T5YIE", "fred", start_date, end_date)
    breakeven = breakeven.resample("W-FRI").last().ffill()
    weekly["Breakeven"] = breakeven["T5YIE"]
except Exception as e:
    print("⚠️  FRED data not available:", e)
    weekly["Breakeven"] = None

# ------------------------------------------
# Compute Trend Indicators
# ------------------------------------------
weekly["MA_short"] = weekly["Ratio"].rolling(window=10, min_periods=1).mean()
weekly["MA_long"]  = weekly["Ratio"].rolling(window=30, min_periods=1).mean()
weekly["ROC_12"]   = weekly["Ratio"].pct_change(periods=12).fillna(0)

# ------------------------------------------
# User Input for Switching Logic
# ------------------------------------------
print("\nSelect switching logic:")
print("1 - Trend model (MA + ROC)")
print("2 - Fundamental model (Breakeven)")
print("3 - Hybrid model (MA + Breakeven + ROC)")
choice = input("Enter your choice (1/2/3): ").strip()

# ------------------------------------------
# Define Switching Logic
# ------------------------------------------
weekly["Signal"] = "HOLD"

if choice == "1":
    cond = (weekly["MA_short"] > weekly["MA_long"]) & (weekly["ROC_12"] > 0)
    weekly.loc[cond, "Signal"] = "VTIP"
    weekly.loc[~cond, "Signal"] = "BIL"

elif choice == "2":
    weekly.loc[weekly["Breakeven"] > 2.25, "Signal"] = "VTIP"
    weekly.loc[weekly["Breakeven"] < 2.00, "Signal"] = "BIL"

elif choice == "3":
    cond1 = weekly["MA_short"] > weekly["MA_long"]
    cond2 = weekly["Breakeven"] > 2.25
    cond3 = weekly["ROC_12"] > 0
    weekly.loc[cond1 & cond2 & cond3, "Signal"] = "VTIP"
    weekly.loc[~(cond1 & cond2 & cond3), "Signal"] = "BIL"

else:
    print("Invalid input. Defaulting to Trend model")
    cond = (weekly["MA_short"] > weekly["MA_long"]) & (weekly["ROC_12"] > 0)
    weekly.loc[cond, "Signal"] = "VTIP"
    weekly.loc[~cond, "Signal"] = "BIL"

# ------------------------------------------
# Compute Weekly Returns
# ------------------------------------------
weekly["Return_VTIP"] = weekly["VTIP"].pct_change().fillna(0)
weekly["Return_BIL"]  = weekly["BIL"].pct_change().fillna(0)

# Strategy return based on signal
def compute_strategy_return(row):
    if row["Signal"]=="VTIP":
        return row["Return_VTIP"]
    elif row["Signal"]=="BIL":
        return row["Return_BIL"]
    else:
        return 0

weekly["Return_Strategy"] = weekly.apply(compute_strategy_return, axis=1)

# Compute cumulative returns
weekly["Cumulative_VTIP"] = (1 + weekly["Return_VTIP"]).cumprod()
weekly["Cumulative_BIL"]  = (1 + weekly["Return_BIL"]).cumprod()
weekly["Cumulative_Strategy"] = (1 + weekly["Return_Strategy"]).cumprod()

# ------------------------------------------
# Plot Results
# ------------------------------------------
plt.figure(figsize=(12, 6))
plt.plot(weekly.index, weekly["Cumulative_VTIP"], label="Buy & Hold VTIP", color="blue")
plt.plot(weekly.index, weekly["Cumulative_BIL"], label="Buy & Hold BIL", color="red")
plt.plot(weekly.index, weekly["Cumulative_Strategy"], label="Switching Strategy", color="green", linewidth=2)

plt.title("VTIP vs BIL Switching Strategy Backtest (5-Year, Weekly)")
plt.ylabel("Cumulative Return (Normalized to 1)")
plt.legend()
plt.grid(True)
plt.show()

# ------------------------------------------
# Summary Output
# ------------------------------------------
latest_signal = weekly["Signal"].iloc[-1]
print(f"\nLatest model signal: {latest_signal}")
if weekly["Breakeven"].notna().any():
    print(f"Last Breakeven Inflation: {weekly['Breakeven'].dropna().iloc[-1]:.2f}%")

print("\nMost recent weeks sample:")
print(weekly[["VTIP","BIL","Ratio","Breakeven","Signal","Return_Strategy","Cumulative_Strategy"]].tail(10))


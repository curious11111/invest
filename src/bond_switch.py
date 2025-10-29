# ==========================================
# VTIP vs BIL Switching Model (5-Year, Weekly)
# ==========================================

import pandas as pd
import yfinance as yf
import matplotlib.pyplot as plt
from pandas_datareader import data as pdr
import datetime

# ------------------------------------------
# SETTINGS
# ------------------------------------------

# Time window (5 years back)
end_date = datetime.date.today()
start_date = end_date - datetime.timedelta(weeks=52 * 5)

# Download VTIP and BIL prices from Yahoo Finance
tickers = ["VTIP", "BIL"]
data = yf.download(tickers, start=start_date, end=end_date)["Adj Close"]

# Resample to weekly frequency (Friday close)
weekly = data.resample("W-FRI").last()

# Compute VTIP/BIL ratio
weekly["Ratio"] = weekly["VTIP"] / weekly["BIL"]

# ------------------------------------------
# Pull 5-Year Breakeven Inflation (from FRED)
# ------------------------------------------

try:
    from pandas_datareader.data import DataReader
    breakeven = DataReader("T5YIE", "fred", start_date, end_date)
    breakeven = breakeven.resample("W-FRI").last().ffill()
    weekly["Breakeven"] = breakeven["T5YIE"]
except Exception as e:
    print("FRED data not available. Please install 'pandas_datareader' or check your internet.")
    weekly["Breakeven"] = None

# ------------------------------------------
# Compute Trend Indicators
# ------------------------------------------

# Moving Averages (short = 10 weeks, long = 30 weeks)
weekly["MA_short"] = weekly["Ratio"].rolling(window=10).mean()
weekly["MA_long"] = weekly["Ratio"].rolling(window=30).mean()

# Rate of Change (momentum)
weekly["ROC_12"] = weekly["Ratio"].pct_change(periods=12)

# ------------------------------------------
# User Input for Switching Logic
# ------------------------------------------

print("\nSelect switching logic:")
print("1 - Trend model (based on VTIP/BIL moving averages)")
print("2 - Fundamental model (based on breakeven inflation)")
print("3 - Hybrid model (both combined)")

choice = input("Enter your choice (1/2/3): ").strip()

# ------------------------------------------
# Define Switching Logic
# ------------------------------------------

weekly["Signal"] = "HOLD"

if choice == "1":
    # Trend model
    weekly.loc[weekly["MA_short"] > weekly["MA_long"], "Signal"] = "VTIP"
    weekly.loc[weekly["MA_short"] <= weekly["MA_long"], "Signal"] = "BIL"

elif choice == "2":
    # Fundamental model
    weekly.loc[weekly["Breakeven"] > 2.25, "Signal"] = "VTIP"
    weekly.loc[weekly["Breakeven"] < 2.00, "Signal"] = "BIL"

elif choice == "3":
    # Hybrid: both conditions must agree
    cond1 = weekly["MA_short"] > weekly["MA_long"]
    cond2 = weekly["Breakeven"] > 2.25
    weekly.loc[cond1 & cond2, "Signal"] = "VTIP"
    weekly.loc[~(cond1 & cond2), "Signal"] = "BIL"

else:
    print("Invalid input. Defaulting to Trend model.")
    weekly.loc[weekly["MA_short"] > weekly["MA_long"], "Signal"] = "VTIP"
    weekly.loc[weekly["MA_short"] <= weekly["MA_long"], "Signal"] = "BIL"

# ------------------------------------------
# Plot Results
# ------------------------------------------

plt.figure(figsize=(12, 6))
plt.plot(weekly.index, weekly["Ratio"], label="VTIP / BIL Ratio", color="blue")
plt.plot(weekly.index, weekly["MA_short"], label="10W MA", color="orange", alpha=0.8)
plt.plot(weekly.index, weekly["MA_long"], label="30W MA", color="red", alpha=0.8)

# Highlight switch zones
vtip_zones = weekly[weekly["Signal"] == "VTIP"].index
bil_zones = weekly[weekly["Signal"] == "BIL"].index
plt.fill_between(weekly.index, weekly["Ratio"].min(), weekly["Ratio"].max(),
                 where=weekly["Signal"] == "VTIP", color="green", alpha=0.1, label="VTIP Zone")
plt.fill_between(weekly.index, weekly["Ratio"].min(), weekly["Ratio"].max(),
                 where=weekly["Signal"] == "BIL", color="red", alpha=0.1, label="BIL Zone")

plt.title("VTIP vs BIL Switching Model (5-Year, Weekly Data)")
plt.ylabel("VTIP/BIL Price Ratio")
plt.legend()
plt.grid(True)
plt.show()

# ------------------------------------------
# Summary Output
# ------------------------------------------

latest_signal = weekly["Signal"].iloc[-1]
print(f"\nLatest model signal: {latest_signal}")
print(f"Last Breakeven Inflation: {weekly['Breakeven'].dropna().iloc[-1]:.2f}%")
print("\nSample of most recent weeks:")
print(weekly[["VTIP", "BIL", "Ratio", "Breakeven", "Signal"]].tail(10))


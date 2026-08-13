import yfinance as yf
from fredapi import Fred
from dotenv import load_dotenv
import os

load_dotenv()
fred_key = os.getenv("FRED_API_KEY")
BASE_DIR = "../data/raw"
START_DATE, END_DATE = "2018-01-01", "2024-12-31"
os.makedirs(BASE_DIR, exist_ok=True)

ok = True
def safe_save(df, path, name, min_rows=100):
    global ok
    if df is None or len(df) < min_rows:
        print(f"WARNING: {name} returned {0 if df is None else len(df)} rows — skipping save")
        ok = False
        return
    df.to_csv(path)
    print(f"{name} saved: {len(df)} rows")

safe_save(yf.download("JPM", start=START_DATE, end=END_DATE, auto_adjust=True), f"{BASE_DIR}/JPM.csv", "JPM")
safe_save(yf.download("^VIX", start=START_DATE, end=END_DATE, auto_adjust=True), f"{BASE_DIR}/VIX.csv", "VIX")

try:
    fred = Fred(api_key=fred_key)
    t10 = fred.get_series("DGS10", observation_start=START_DATE, observation_end=END_DATE)
    t3m = fred.get_series("DGS3MO", observation_start=START_DATE, observation_end=END_DATE)
    safe_save(t10.to_frame("rate"), f"{BASE_DIR}/treasury_10y.csv", "Treasury 10Y")
    safe_save(t3m.to_frame("rate"), f"{BASE_DIR}/treasury_3m.csv", "Treasury 3M")
except Exception as e:
    print(f"WARNING: FRED failed — {e}")
    ok = False

if not ok:
    raise SystemExit("Collection incomplete — existing data preserved, do NOT push")
print("Data collection complete")
"""
Collect JPM daily sentiment scores from Alpha Vantage.
Run this script daily until full 2018-2024 history is collected.
Safe to run multiple times — skips already-collected months.
"""

import os
import requests
import pandas as pd
from datetime import datetime, timedelta
from pathlib import Path
from dotenv import load_dotenv
import time

load_dotenv()
API_KEY = os.getenv("ALPHA_VANTAGE_KEY")
OUTPUT = Path(__file__).parent.parent / "data" / "raw" / "sentiment.csv"
START = "2018-01-01"
END = "2024-12-31"


def get_collected_months():
    if not OUTPUT.exists():
        return set()
    df = pd.read_csv(OUTPUT)
    df["date"] = pd.to_datetime(df["date"])
    return set(df["date"].dt.to_period("M").astype(str).unique())


def collect_month(year, month):
    start = datetime(year, month, 1)
    if month == 12:
        end = datetime(year + 1, 1, 1) - timedelta(days=1)
    else:
        end = datetime(year, month + 1, 1) - timedelta(days=1)

    time_from = start.strftime("%Y%m%dT0000")
    time_to = end.strftime("%Y%m%dT2359")

    url = (f"https://www.alphavantage.co/query?function=NEWS_SENTIMENT"
           f"&tickers=JPM&apikey={API_KEY}&limit=200"
           f"&time_from={time_from}&time_to={time_to}")

    r = requests.get(url)
    data = r.json()

    if "feed" not in data:
        print(f"  {year}-{month:02d}: no data — {data.get('Note', data.get('Information', 'unknown'))}")
        return []

    rows = []
    for article in data["feed"]:
        date = article["time_published"][:8]
        score = float(article["overall_sentiment_score"])
        rows.append({"date": date, "sentiment_score": score})

    print(f"  {year}-{month:02d}: {len(rows)} articles")
    return rows


def run():
    collected = get_collected_months()
    print(f"Already collected: {len(collected)} months")

    start_dt = datetime.strptime(START, "%Y-%m-%d")
    end_dt = datetime.strptime(END, "%Y-%m-%d")

    requests_made = 0
    all_rows = []

    current = start_dt
    while current <= end_dt:
        period = current.strftime("%Y-%m")
        if period in collected:
            current = (current.replace(day=28) + timedelta(days=4)).replace(day=1)
            continue

        rows = collect_month(current.year, current.month)
        all_rows.extend(rows)
        requests_made += 1
        time.sleep(12)  # 5 requests/minute limit

        if requests_made >= 20:  # stay safely under 25/day limit
            print(f"Daily limit reached — run again tomorrow")
            break

        current = (current.replace(day=28) + timedelta(days=4)).replace(day=1)

    if all_rows:
        new_df = pd.DataFrame(all_rows)
        new_df["date"] = pd.to_datetime(new_df["date"], format="%Y%m%d")
        daily = new_df.groupby("date")["sentiment_score"].mean().reset_index()

        if OUTPUT.exists():
            existing = pd.read_csv(OUTPUT, parse_dates=["date"])
            combined = pd.concat([existing, daily]).drop_duplicates("date").sort_values("date")
        else:
            combined = daily

        OUTPUT.parent.mkdir(parents=True, exist_ok=True)
        combined.to_csv(OUTPUT, index=False)
        print(f"Saved: {len(combined)} total days → {OUTPUT}")
    else:
        print("Nothing new collected.")


if __name__ == "__main__":
    run()
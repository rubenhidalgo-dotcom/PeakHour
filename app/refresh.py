"""Publish one complete Monday input file after validating the whole forecast."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from io import BytesIO
import json
import os
from pathlib import Path
import tempfile
from urllib.request import Request, urlopen

import pandas as pd

from engine import ROOT, SPR, add_index, due_issue, retail_rows, run_issue
from features import ZONE, forecast_grid

STAC = "https://data.geo.admin.ch/api/stac/v1/collections/ch.meteoschweiz.ogd-local-forecasting/items"
PARAMETERS = ("tre200h0", "jww003i0")
# MeteoSwiss weather-symbol table. Mixed rain/snow maps to snow, thunderstorms to rain.
CODES = {
    "clear": (1, 101),
    "partly-cloudy": (2, 3, 26, 102, 103, 126),
    "cloudy": (4, 5, 35, 104, 105, 135),
    "fog": (27, 28, 127, 128),
    "rain": (6, 9, 12, 13, 14, 17, 20, 23, 24, 25, 29, 32, 33, 36, 38, 40, 41),
    "snow": (7, 8, 10, 11, 15, 16, 18, 19, 21, 22, 30, 31, 34, 37, 39, 42),
}
SYMBOL = {code: name for name, group in CODES.items() for code in group}
for code in tuple(SYMBOL):
    if code < 100:
        SYMBOL.setdefault(code + 100, SYMBOL[code])


def get(url):
    req = Request(url, headers={"User-Agent": "PeakHour/1.0 (MeteoSwiss Open Data)"})
    with urlopen(req, timeout=90) as response:
        return response.read()


def candidates(issue, day):
    url = f"{STAC}/{day:%Y%m%d}-ch"
    doc = json.loads(get(url))
    runs = {}
    for key, asset in doc["assets"].items():
        fields = key.lower().split(".")
        if len(fields) < 4 or fields[-2] not in PARAMETERS:
            continue
        available = pd.Timestamp(asset.get("updated") or asset["created"])
        if available <= issue:
            runs.setdefault(fields[-3], {})[fields[-2]] = (asset["href"], available)
    return [(k, v) for k, v in sorted(runs.items(), reverse=True) if set(v) == set(PARAMETERS)]


def download_point(item):
    parameter, (url, available) = item
    # Scan bulky nationwide CSVs in chunks. Only the ZIP-8001 row series is retained.
    chunks = pd.read_csv(BytesIO(get(url)), sep=";", encoding="latin1", chunksize=100000,
                         usecols=["point_id", "point_type_id", "Date", parameter])
    point = pd.concat([c.loc[c.point_id.eq(800100) & c.point_type_id.eq(2)] for c in chunks])
    point["timestamp"] = pd.to_datetime(point.Date.astype(str), format="%Y%m%d%H%M", utc=True)
    # The provider labels its preceding-hour mean / trailing-three-hour symbol at interval end.
    point["timestamp"] -= pd.Timedelta(hours=1)
    return point.set_index("timestamp")[parameter], available


def fetch_weather(day):
    grid = forecast_grid(str(day))
    issue = grid.issued_at.iat[0]
    run_list = candidates(issue, day)
    if not run_list:
        run_list = candidates(issue, day - timedelta(days=1))
    hours = pd.DatetimeIndex(grid.timestamp.unique()).sort_values()
    for vintage, assets in run_list:
        with ThreadPoolExecutor(max_workers=2) as pool:
            (temperature, at_temp), (symbols, at_symbol) = pool.map(download_point, [(p, assets[p]) for p in PARAMETERS])
        weather = pd.DataFrame({"timestamp": hours, "temperature": temperature.reindex(hours).to_numpy(),
                                "weather_condition": symbols.reindex(hours).map(SYMBOL).to_numpy(),
                                "available_at": max(at_temp, at_symbol), "vintage": vintage})
        if weather[["temperature", "weather_condition"]].notna().all().all():
            return weather
    raise ValueError("No complete Zürich weather vintage available by 05:00. Previous issue retained.")


def publish(day, weather, folder):
    rows = run_issue(str(day), weather)
    index = add_index(retail_rows(rows, SPR))
    if index.visitor_index.notna().sum() == 0:
        raise ValueError("Missing store reference profile for this issue.")
    if len(rows) != 3 * rows.timestamp.nunique():
        raise ValueError("Incomplete street-site coverage.")
    folder.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=folder, suffix=".tmp", delete=False) as handle:
        tmp = Path(handle.name)
        weather.to_csv(handle, index=False)
    try:
        os.replace(tmp, folder / f"{day}.csv")
    finally:
        tmp.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--issue", type=date.fromisoformat)
    parser.add_argument("--weather-file", type=Path, help="Prepared issue-specific weather CSV")
    args = parser.parse_args()
    now = pd.Timestamp.now(tz=ZONE)
    day = args.issue or due_issue(now)
    if day.weekday() != 0 or pd.Timestamp(f"{day} 05:00", tz=ZONE) > now:
        raise ValueError("Choose a Monday issue whose Zürich 05:00 cutoff has passed.")
    folder = ROOT / "weather"
    dest = folder / f"{day}.csv"
    if dest.exists():
        run_issue(str(day), pd.read_csv(dest))
        print("Issue already available:", day)
        return
    weather = pd.read_csv(args.weather_file) if args.weather_file else fetch_weather(day)
    publish(day, weather, folder)
    print("Published validated weather for", day)


if __name__ == "__main__":
    main()

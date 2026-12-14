#!/usr/bin/env python3
"""
Synthetic hourly store-visitor datasets for three shops on Zurich's Bahnhofstrasse.

Inputs
------
1. hystreet pedestrian counts of the City of Zurich (hourly, per measuring site)
2. popular_times.json  - Google Maps "popular times" (usual value, 0-100) per store,
                          weekday and hour (created by extract_popular_times.py)

Output
------
One CSV per store with real street / weather data, calendar and event flags and the
synthetic target `visitor_index` (0-100, relative to the store's own busiest hours).

Model (per store and opening hour)
----------------------------------
    raw = popular_times(weekday, hour)
          * street_factor      = clip(street_count / typical_count, lo, hi) ** beta
          * weather_factor     (store specific)
          * temperature_factor (store specific)
          * calendar_factor    (season, gift occasions, school holidays, ...)
          * event_factor       (Black Friday, Sechselaeuten, Street Parade, ...)
          * noise              (day-level * hour-level, log-normal)
    visitor_index = 100 * raw / (99.9th percentile of raw), capped at 100

All effect sizes are ASSUMPTIONS (see assumptions PDF) and can be changed in STORES below.

Usage
-----
    python generate_store_datasets.py --hystreet hystreet.csv \
        --popular-times popular_times.json --out-dir output
"""
import argparse
import json
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 42
TZ = "Europe/Zurich"
WEEKDAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]

# --------------------------------------------------------------------------------------
# 1. Store configuration - every number here is an assumption, edit freely
# --------------------------------------------------------------------------------------
STORES = {
    "coop_city": dict(
        name="Coop City", pt_key="CoopCity", location="Bahnhofstrasse (Mitte)",
        beta=0.60,                       # elasticity to street-traffic deviations
        weather=dict(clear=0.96, partly_cloudy=1.00, cloudy=1.00, rain=1.10,
                     snow=1.08, fog=1.00, wind=1.03),
        temp=dict(cold_below=2, cold_effect=+0.03, hot_above=26, hot_effect=+0.05),
        christmas_season=1.15, christmas_final_days=1.10, easter_season=1.08,
        valentines=1.03, mothers_day=1.05, summer_tourism=0.97, school_holiday=0.95,
        winter_sale=1.08, payday=1.04, day_before_holiday=1.12,
        black_friday=1.30, black_friday_saturday=1.15, lights_switch_on=1.10,
        sunday_sale=0.85, sechselaeuten=0.70, street_parade=0.90, zueri_faescht=1.05,
        sigma_day=0.05, sigma_hour=0.08,
    ),
    "spruengli": dict(
        name="Confiserie Spruengli", pt_key="Spruengli", location="Bahnhofstrasse (Süd)",
        beta=0.50,
        weather=dict(clear=0.97, partly_cloudy=1.00, cloudy=1.00, rain=1.05,
                     snow=1.08, fog=1.02, wind=1.00),
        temp=dict(cold_below=8, cold_effect=+0.08, hot_above=22, hot_effect=-0.10),
        christmas_season=1.30, christmas_final_days=1.15, easter_season=1.35,
        valentines=1.20, mothers_day=1.20, summer_tourism=1.08, school_holiday=1.00,
        winter_sale=0.92, payday=1.00, day_before_holiday=1.10,
        black_friday=1.00, black_friday_saturday=1.00, lights_switch_on=1.20,
        sunday_sale=0.90, sechselaeuten=0.85, street_parade=0.75, zueri_faescht=1.10,
        sigma_day=0.06, sigma_hour=0.10,
    ),
    "swatch": dict(
        name="Swatch Store", pt_key="Swatch", location="Bahnhofstrasse (Nord)",
        beta=0.35,
        weather=dict(clear=1.04, partly_cloudy=1.02, cloudy=1.00, rain=0.93,
                     snow=0.92, fog=0.97, wind=0.97),
        temp=dict(cold_below=5, cold_effect=-0.04, hot_above=15, hot_effect=+0.05),
        christmas_season=1.25, christmas_final_days=1.15, easter_season=1.00,
        valentines=1.10, mothers_day=1.05, summer_tourism=1.15, school_holiday=1.05,
        winter_sale=1.03, payday=1.05, day_before_holiday=1.00,
        black_friday=1.15, black_friday_saturday=1.08, lights_switch_on=1.05,
        sunday_sale=0.85, sechselaeuten=0.60, street_parade=0.70, zueri_faescht=0.90,
        sigma_day=0.08, sigma_hour=0.15,
    ),
}
STREET_CLIP = (0.4, 2.0)      # street anomaly is capped before it is passed to the store
TEMP_RAMP = 10.0              # degrees C over which a temperature effect builds up fully
SUNDAY_SALE_HOURS = range(11, 18)   # 11:00-18:00
EARLY_CLOSING_HOUR = 16       # 24 and 31 December: stores close at 16:00

# --------------------------------------------------------------------------------------
# 2. Calendar (City of Zurich)
# --------------------------------------------------------------------------------------
def easter_sunday(year: int) -> date:
    a, b, c = year % 19, year // 100, year % 100
    d, e = b // 4, b % 4
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i, k = c // 4, c % 4
    l = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * l) // 451
    month = (h + l - 7 * m + 114) // 31
    day = (h + l - 7 * m + 114) % 31 + 1
    return date(year, month, day)


def public_holidays(year: int) -> dict:
    e = easter_sunday(year)
    return {
        date(year, 1, 1): "New Year", date(year, 1, 2): "Berchtoldstag",
        e - timedelta(2): "Good Friday", e + timedelta(1): "Easter Monday",
        date(year, 5, 1): "Labour Day", e + timedelta(39): "Ascension Day",
        e + timedelta(50): "Whit Monday", date(year, 8, 1): "Swiss National Day",
        date(year, 12, 25): "Christmas Day", date(year, 12, 26): "St. Stephen's Day",
    }


def drange(a: str, b: str):
    a, b = date.fromisoformat(a), date.fromisoformat(b)
    return [a + timedelta(n) for n in range((b - a).days + 1)]


# School holidays, Volksschule Stadt Zuerich (2025/26 from autumn 2025 on: derived from the
# recurring pattern, see assumptions PDF)
SCHOOL_HOLIDAYS = [
    ("autumn", "2021-10-11", "2021-10-22"), ("christmas", "2021-12-20", "2021-12-31"),
    ("sport", "2022-02-14", "2022-02-25"), ("spring", "2022-04-18", "2022-04-29"),
    ("summer", "2022-07-18", "2022-08-19"), ("autumn", "2022-10-10", "2022-10-21"),
    ("christmas", "2022-12-26", "2023-01-06"), ("sport", "2023-02-13", "2023-02-24"),
    ("spring", "2023-04-24", "2023-05-05"), ("summer", "2023-07-17", "2023-08-18"),
    ("autumn", "2023-10-09", "2023-10-20"), ("christmas", "2023-12-25", "2024-01-05"),
    ("sport", "2024-02-12", "2024-02-23"), ("spring", "2024-04-22", "2024-05-03"),
    ("summer", "2024-07-15", "2024-08-16"), ("autumn", "2024-10-07", "2024-10-18"),
    ("christmas", "2024-12-23", "2025-01-03"), ("sport", "2025-02-10", "2025-02-21"),
    ("spring", "2025-04-21", "2025-05-02"), ("summer", "2025-07-14", "2025-08-15"),
    ("autumn", "2025-10-06", "2025-10-17"), ("christmas", "2025-12-22", "2026-01-02"),
    ("sport", "2026-02-09", "2026-02-20"), ("spring", "2026-04-20", "2026-05-01"),
    ("summer", "2026-07-13", "2026-08-14"), ("autumn", "2026-10-05", "2026-10-16"),
    ("christmas", "2026-12-21", "2027-01-01"),     # zh.ch school calendar 2026/27
]
# include the weekends inside / at the end of each holiday block
SCHOOL_HOLIDAY_DAYS = {}
for _name, _a, _b in SCHOOL_HOLIDAYS:
    _start = date.fromisoformat(_a) - timedelta(2)          # Saturday before
    _end = date.fromisoformat(_b) + timedelta(2)            # Sunday after
    for _d in drange(_start.isoformat(), _end.isoformat()):
        SCHOOL_HOLIDAY_DAYS[_d] = _name

LIGHTS_SWITCH_ON = [date(2021, 11, 25), date(2022, 11, 24), date(2023, 11, 23),
                    date(2024, 11, 21), date(2025, 11, 20),
                    date(2026, 11, 19)]                       # "Lucy" 2026: zuerich.com, zvv.ch
SECHSELAEUTEN = [date(2022, 4, 25), date(2023, 4, 17), date(2024, 4, 15),
                 date(2025, 4, 28), date(2026, 4, 20)]
STREET_PARADE = [date(2022, 8, 13), date(2023, 8, 12), date(2024, 8, 10),
                 date(2025, 8, 9), date(2026, 8, 8)]
ZUERI_FAESCHT = [date(2023, 7, 7), date(2023, 7, 8), date(2023, 7, 9)]
# Sunday sales in the city centre: 1st and 2nd Advent + last Sunday before Christmas Eve
SUNDAY_SALES = [date(2021, 11, 28), date(2021, 12, 5), date(2021, 12, 19),
                date(2022, 11, 27), date(2022, 12, 4), date(2022, 12, 18),
                date(2023, 12, 3), date(2023, 12, 10), date(2023, 12, 17),
                date(2024, 12, 1), date(2024, 12, 8), date(2024, 12, 22),
                date(2025, 11, 30), date(2025, 12, 7), date(2025, 12, 21),
                date(2026, 11, 29), date(2026, 12, 6), date(2026, 12, 20)]   # zuerich.com


def black_friday(year: int) -> date:
    """Friday after the fourth Thursday of November."""
    d = date(year, 11, 1)
    first_thu = d + timedelta((3 - d.weekday()) % 7)
    return first_thu + timedelta(21 + 1)


def mothers_day(year: int) -> date:
    d = date(year, 5, 1)
    return d + timedelta((6 - d.weekday()) % 7 + 7)


def build_calendar(days) -> pd.DataFrame:
    """One row per calendar day with all flags used by the model."""
    rows = []
    for d in days:
        y = d.year
        hol = {**public_holidays(y - 1), **public_holidays(y), **public_holidays(y + 1)}
        e = easter_sunday(y)
        lights = next((x for x in LIGHTS_SWITCH_ON if x.year == y), None)
        bf = black_friday(y)
        md = mothers_day(y)
        rows.append(dict(
            date=d,
            public_holiday=hol.get(d, ""),
            is_day_before_public_holiday=int((d + timedelta(1)) in hol and d not in hol
                                             and d.weekday() != 6),
            school_holiday=SCHOOL_HOLIDAY_DAYS.get(d, "none"),
            is_school_holiday=int(d in SCHOOL_HOLIDAY_DAYS),
            is_christmas_season=int(lights is not None and lights <= d <= date(y, 12, 24)),
            is_christmas_final_days=int(date(y, 12, 15) <= d <= date(y, 12, 24)),
            is_winter_sale=int((d.month == 12 and d.day >= 27) or (d.month == 1 and d.day <= 20)),
            is_easter_season=int(e - timedelta(14) <= d <= e - timedelta(1)),
            is_valentines_period=int(d.month == 2 and 12 <= d.day <= 14),
            is_mothers_day_period=int(md - timedelta(3) <= d <= md - timedelta(1)),
            is_summer_tourism_season=int(d.month in (7, 8)),
            is_payday_period=int(d.day >= 25),
            is_black_friday=int(d == bf),
            is_black_friday_saturday=int(d == bf + timedelta(1)),
            is_lights_switch_on_day=int(d in LIGHTS_SWITCH_ON),
            is_sunday_sale=int(d in SUNDAY_SALES),
            is_sechselaeuten=int(d in SECHSELAEUTEN),
            is_street_parade=int(d in STREET_PARADE),
            is_zueri_faescht=int(d in ZUERI_FAESCHT),
        ))
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------
# 3. Data preparation
# --------------------------------------------------------------------------------------
WEATHER_MAP = {"clear-day": "clear", "clear-night": "clear",
               "partly-cloudy-day": "partly_cloudy", "partly-cloudy-night": "partly_cloudy",
               "cloudy": "cloudy", "rain": "rain", "snow": "snow", "fog": "fog", "wind": "wind"}


def load_street(path: str, location: str) -> pd.DataFrame:
    cols = ["timestamp", "location_name", "weather_condition", "temperature",
            "pedestrians_count", "unverified", "collection_type"]
    df = pd.read_csv(path, usecols=cols)
    df = df[df.location_name == location].copy()
    ts = pd.to_datetime(df.timestamp, utc=True).dt.tz_convert(TZ)
    df["timestamp_local"] = ts
    df["date"] = ts.dt.date
    df["hour"] = ts.dt.hour
    df["weekday"] = ts.dt.weekday
    # --- data quality: sensor outages -------------------------------------------------
    day_sum = df.groupby("date").pedestrians_count.transform("sum")
    df["valid"] = ((day_sum >= 2000) & (df.pedestrians_count > 0)
                   & df.collection_type.notna() & ~df.unverified)
    return df.sort_values("timestamp_local")


def temperature_factor(t, cfg):
    cold = np.clip((cfg["cold_below"] - t) / TEMP_RAMP, 0, 1) * cfg["cold_effect"]
    hot = np.clip((t - cfg["hot_above"]) / TEMP_RAMP, 0, 1) * cfg["hot_effect"]
    return 1 + cold + hot


def generate(store_id: str, cfg: dict, hystreet: str, pt_all: dict,
             rng: np.random.Generator) -> pd.DataFrame:
    pt = pt_all[cfg["pt_key"]]
    df = load_street(hystreet, cfg["location"])
    cal = build_calendar(sorted(df.date.unique()))
    df = df.merge(cal, on="date", how="left")

    # typical street count per weekday and hour (median over all valid observations)
    typical = (df[df.valid].groupby(["weekday", "hour"]).pedestrians_count.median()
               .rename("typical").reset_index())

    # weekly profile; Sunday-sale days use the Saturday profile during 11-18h
    df["profile_day"] = df.weekday
    df.loc[df.is_sunday_sale == 1, "profile_day"] = 5
    df["popular_times_baseline"] = [
        pt.get(WEEKDAYS[pd_], {}).get(str(h), np.nan) for pd_, h in zip(df.profile_day, df.hour)]
    sunday_closed = (df.weekday == 6) & ~((df.is_sunday_sale == 1) & df.hour.isin(SUNDAY_SALE_HOURS))
    early_close = df.date.map(lambda d: d.month == 12 and d.day in (24, 31)) & (df.hour >= EARLY_CLOSING_HOUR)
    is_open = (df.popular_times_baseline.notna() & ~sunday_closed & ~early_close
               & (df.public_holiday == ""))
    dropped_invalid = int((is_open & ~df.valid).sum())
    df = df[is_open & df.valid].copy()

    df = df.merge(typical.rename(columns={"weekday": "profile_day"}),
                  on=["profile_day", "hour"], how="left")
    anomaly = df.pedestrians_count / df.typical
    extra_invalid = anomaly < 0.15            # partial sensor failures
    dropped_invalid += int(extra_invalid.sum())
    df, anomaly = df[~extra_invalid].copy(), anomaly[~extra_invalid]

    # ---- factors ---------------------------------------------------------------------
    f = pd.DataFrame(index=df.index)
    f["street"] = np.clip(anomaly, *STREET_CLIP) ** cfg["beta"]
    df["weather_group"] = df.weather_condition.map(WEATHER_MAP)
    f["weather"] = df.weather_group.map(cfg["weather"])
    f["temperature"] = temperature_factor(df.temperature.to_numpy(), cfg["temp"])

    def on(flag, key):
        return np.where(df[flag] == 1, cfg[key], 1.0)

    f["calendar"] = (on("is_christmas_season", "christmas_season")
                     * on("is_christmas_final_days", "christmas_final_days")
                     * on("is_easter_season", "easter_season")
                     * on("is_valentines_period", "valentines")
                     * on("is_mothers_day_period", "mothers_day")
                     * on("is_summer_tourism_season", "summer_tourism")
                     * np.where((df.is_school_holiday == 1) & (df.school_holiday != "christmas"),
                                cfg["school_holiday"], 1.0)
                     * on("is_winter_sale", "winter_sale")
                     * on("is_payday_period", "payday")
                     * on("is_day_before_public_holiday", "day_before_holiday"))
    afternoon = df.hour >= 14
    evening = df.hour >= 16
    f["event"] = (on("is_black_friday", "black_friday")
                  * on("is_black_friday_saturday", "black_friday_saturday")
                  * on("is_sunday_sale", "sunday_sale")
                  * on("is_street_parade", "street_parade")
                  * on("is_zueri_faescht", "zueri_faescht")
                  * np.where((df.is_sechselaeuten == 1) & afternoon, cfg["sechselaeuten"], 1.0)
                  * np.where((df.is_lights_switch_on_day == 1) & evening, cfg["lights_switch_on"], 1.0))

    # ---- noise: one shock per day (shared by all hours) and one per hour ---------------
    days = df.date.unique()
    day_shock = pd.Series(rng.normal(0, cfg["sigma_day"], len(days)), index=days)
    noise = np.exp(df.date.map(day_shock).to_numpy() + rng.normal(0, cfg["sigma_hour"], len(df)))

    raw = df.popular_times_baseline * f.prod(axis=1) * noise
    scale = np.percentile(raw, 99.9)
    df["visitor_index"] = np.minimum(100 * raw / scale, 100).round(1)

    # ---- tidy output -------------------------------------------------------------------
    ts = df.timestamp_local
    event = np.select(
        [df.is_sechselaeuten == 1, df.is_street_parade == 1, df.is_zueri_faescht == 1,
         df.is_black_friday == 1, df.is_black_friday_saturday == 1, df.is_sunday_sale == 1,
         df.is_lights_switch_on_day == 1],
        ["sechselaeuten", "street_parade", "zueri_faescht", "black_friday",
         "black_friday_saturday", "sunday_sale", "christmas_lights_switch_on"], default="none")
    out = pd.DataFrame({
        "timestamp_local": ts.dt.strftime("%Y-%m-%d %H:%M"),
        "date": ts.dt.strftime("%Y-%m-%d"),
        "year": ts.dt.year, "month": ts.dt.month, "day": ts.dt.day, "hour": df.hour,
        "weekday": df.weekday, "weekday_name": [WEEKDAYS[w] for w in df.weekday],
        "store": cfg["name"], "location": cfg["location"],
        "street_pedestrians": df.pedestrians_count,
        "weather_condition": df.weather_condition, "weather_group": df.weather_group,
        "temperature_c": df.temperature.round(1),
        "popular_times_baseline": df.popular_times_baseline,
        "event": event,
        "school_holiday": df.school_holiday,
    })
    flags = [c for c in cal.columns if c.startswith("is_")]
    for c in flags:
        out[c] = df[c].to_numpy()
    out["visitor_index"] = df.visitor_index.to_numpy()
    out = out.reset_index(drop=True)
    out.attrs["dropped_invalid"] = dropped_invalid
    out.attrs["scale"] = scale
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--hystreet", required=True, help="hystreet CSV of the City of Zurich")
    ap.add_argument("--popular-times", default="popular_times.json")
    ap.add_argument("--out-dir", default="output")
    ap.add_argument("--seed", type=int, default=SEED)
    a = ap.parse_args()

    pt_all = json.load(open(a.popular_times))
    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for i, (store_id, cfg) in enumerate(STORES.items()):
        rng = np.random.default_rng(a.seed + i)
        df = generate(store_id, cfg, a.hystreet, pt_all, rng)
        path = out_dir / f"synthetic_{store_id}.csv"
        df.to_csv(path, index=False)
        print(f"{cfg['name']:22s} {len(df):6d} rows  {df.date.min()} .. {df.date.max()}  "
              f"dropped (sensor outage): {df.attrs['dropped_invalid']:5d}  -> {path}")


if __name__ == "__main__":
    main()

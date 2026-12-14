"""Read one issued weather extract and run the frozen model on all seven local dates."""
from datetime import timedelta
from functools import lru_cache
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from dateutil.easter import easter

from features import CONDITIONS, SITES, ZONE, forecast_grid, predict

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "runtime"
META = json.loads((DATA / "model.json").read_text())
STORES = {"Sprüngli · Bahnhofstrasse 67": "Süd", "Coop City": "Mitte", "Swatch Store": "Nord"}
SPR = next(iter(STORES))


@lru_cache(maxsize=1)
def load_model():
    path = DATA / "street_model.joblib"
    if hashlib.sha256(path.read_bytes()).hexdigest() != META["model_sha256"]:
        raise ValueError("The street model differs from the frozen release.")
    bundle = joblib.load(path)
    if bundle["columns"] != META["feature_order"]:
        raise ValueError("The saved model feature order differs from its manifest.")
    return bundle


def add_calendar(rows):
    local = rows.timestamp.dt.tz_convert(ZONE)
    rows = rows.assign(local=local, date=local.dt.strftime("%Y-%m-%d"), hour=local.dt.hour,
                       weekday=local.dt.weekday, month=local.dt.month, day_of_year=local.dt.dayofyear,
                       weekend=(local.dt.weekday >= 5).astype(int))
    cal = pd.read_csv(DATA / "calendar.csv")
    rows = rows.merge(cal, on="date", how="left", validate="many_to_one")
    if not rows[["is_public_holiday", "is_school_vacation"]].isin([0, 1]).all().all():
        raise ValueError("The operational Zürich calendar does not cover this issue.")
    return rows


def run_issue(issue_date, weather):
    grid = forecast_grid(issue_date)
    w = weather.copy()
    for col in ("timestamp", "available_at"):
        if not w[col].astype(str).str.contains(r"(?:Z|[+-]\d\d:\d\d)$").all():
            raise ValueError(f"{col} requires a UTC offset.")
        w[col] = pd.to_datetime(w[col], utc=True)
    if w.available_at.gt(grid.issued_at.iat[0]).any():
        raise ValueError("Weather published after the issue time.")
    if w.timestamp.duplicated().any() or set(w.timestamp) != set(grid.timestamp):
        raise ValueError("Weather must cover each target hour exactly once.")
    w["temperature"] = pd.to_numeric(w.temperature)
    if not np.isfinite(w.temperature).all() or not w.weather_condition.isin(CONDITIONS).all():
        raise ValueError("Invalid weather measurements or symbols.")
    rows = add_calendar(grid.merge(w, on="timestamp", validate="many_to_one"))
    rows["site"] = rows.location_id.map(SITES)
    rows["pedestrians"] = predict(load_model(), rows)
    if not np.isfinite(rows.pedestrians).all():
        raise ValueError("Invalid street forecast.")
    return rows


def retail_rows(street, store):
    rows = street.loc[street.site.eq(STORES[store])].copy()
    hours = pd.read_csv(DATA / "opening_hours.csv")
    hours = hours.loc[hours.store.eq(store)]
    hours = hours.set_index("weekday")
    rows["opens"] = rows.weekday.map(hours.opens)
    rows["closes"] = rows.weekday.map(hours.closes)
    closed = rows.is_public_holiday.eq(1) | rows.local_observance_name.eq("Berchtoldstag")
    rows.loc[closed, ["opens", "closes"]] = np.nan
    special = pd.read_csv(DATA / "special_hours.csv")
    for ex in special.loc[special.store.eq(store)].itertuples():
        rows.loc[rows.date.eq(ex.date), ["opens", "closes"]] = [ex.opens, ex.closes]
    return rows.loc[rows.hour.ge(rows.opens) & rows.hour.lt(rows.closes)].copy()


def add_index(rows, uplift=0):
    if uplift not in (0, 15, 35):
        raise ValueError("Unknown Easter scenario.")
    rows = rows.copy()
    # Sunday shopping uses the Saturday profile at the same hour, as in the original app.
    rows["profile_weekday"] = rows.weekday.clip(upper=5)
    for filename in ("spruengli_weekly_profile.csv", "store_reference.csv"):
        profile = pd.read_csv(DATA / filename).rename(columns={"weekday": "profile_weekday"})
        rows = rows.merge(profile, on=["profile_weekday", "hour"], how="left", validate="many_to_one")
    cfg = META["config"]
    ratio = (rows.pedestrians / rows.typical).clip(cfg["street_ratio_floor"], cfg["street_ratio_ceiling"])
    base = 100 * rows.popular_times_baseline * ratio.pow(cfg["street_elasticity"]) / META["store_scale"]
    lead = rows.local.dt.date.map(lambda d: (easter(d.year) - d).days)
    rows["visitor_index"] = (base * (1 + lead.between(1, 14) * uplift / 100)).clip(0, 100)
    return rows


def rank_windows(rows, measure, length, earliest=None):
    if length < 1:
        raise ValueError("Duration must be positive.")
    if earliest is not None:
        rows = rows.loc[rows.local.ge(earliest)]
    slots = []
    for _, day in rows.dropna(subset=[measure]).groupby("date"):
        day = day.sort_values("timestamp")
        for end in range(length, len(day) + 1):
            part = day.iloc[end-length:end]
            start, last = part.local.iloc[[0, -1]]
            if last - start != pd.Timedelta(hours=length - 1):
                continue
            value = part[measure].mean() if measure == "visitor_index" else part[measure].sum()
            slots.append((start, last + pd.Timedelta(hours=1), value, part.pedestrians.sum()))
    result = pd.DataFrame(slots, columns=["start", "end", "score", "street_total"])
    return result.sort_values(["score", "start"], ascending=[False, True], ignore_index=True)


def calendar_event(store, action, start, end):
    def utc(t):
        return t.tz_convert("UTC").strftime("%Y%m%dT%H%M%SZ")
    uid = hashlib.sha256(f"{store}|{action}|{start}|{end}".encode()).hexdigest()[:24]
    return "\r\n".join(["BEGIN:VCALENDAR", "VERSION:2.0", "PRODID:-//PeakHour//EN", "BEGIN:VEVENT",
        f"UID:{uid}@peakhour", f"DTSTAMP:{utc(pd.Timestamp.now(tz='UTC'))}",
        f"DTSTART:{utc(start)}", f"DTEND:{utc(end)}", f"SUMMARY:{action} – {store}",
        "LOCATION:Bahnhofstrasse\\, Zürich", "END:VEVENT", "END:VCALENDAR", ""])


def due_issue(now):
    local = now.tz_convert(ZONE)
    monday = local.date() - timedelta(days=local.weekday())
    if local.weekday() == 0 and local.hour < 5:
        monday -= timedelta(days=7)
    return monday


def driver_effects(rows):
    """Exact four-group Shapley values relative to sampled same-site, same-hour training inputs."""
    from math import comb
    from features import matrix

    bundle = load_model()
    actual = matrix(rows, bundle["groups"], bundle["names"]).set_index("hour", drop=False)
    reference = pd.read_csv(DATA / "explanation_reference.csv.gz")
    reference = reference.loc[reference[f"site_{rows.location_id.iat[0]}"].eq(1)].copy()
    actual = actual.loc[reference.hour].reset_index(drop=True)
    reference = reference.reset_index(drop=True)
    groups = {
        "weekday": ["weekday", "weekend"],
        "weather": [c for c in actual if c.startswith("weather_") or c == "temperature_c"],
        "season": ["month", "day_of_year"],
        "events": [c for c in actual if c.startswith(("is_", "observance_"))],
    }
    combinations = []
    for mask in range(1 << len(groups)):
        mixed = reference.copy()
        for bit, cols in enumerate(groups.values()):
            if mask & (1 << bit):
                mixed[cols] = actual[cols]
        combinations.append(mixed)
    estimates = np.maximum(0, bundle["model"].predict(pd.concat(combinations)))
    values = estimates.reshape(len(combinations), len(reference)).mean(axis=1)
    effects = {}
    for i, name in enumerate(groups):
        effects[name] = sum((values[mask | (1 << i)] - v) / (4 * comb(3, mask.bit_count()))
                            for mask, v in enumerate(values) if not mask & (1 << i))
    return values[0], effects

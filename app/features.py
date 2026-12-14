import numpy as np
import pandas as pd

ZONE = "Europe/Zurich"
SITES = {329: "Mitte", 330: "Süd", 331: "Nord"}
KEY = ["timestamp", "location_id"]
CONDITIONS = ("clear", "partly-cloudy", "cloudy", "rain", "snow", "fog", "wind")

def matrix(rows, groups, names):
    x = rows[['hour','weekday','month','day_of_year','weekend']].copy()
    for site in SITES:
        x[f'site_{site}'] = rows.location_id.eq(site).astype(int)
    if 'weather' in groups:
        x['temperature_c'] = rows.temperature
        for condition in CONDITIONS:
            x['weather_' + condition] = rows.weather_condition.eq(condition).astype('Float64').astype(float)
    if 'lag' in groups: x['lag14_count'] = rows.lag14_count
    if 'school' in groups: x['is_school_vacation'] = rows.is_school_vacation
    if 'public' in groups: x['is_public_holiday'] = rows.is_public_holiday
    if 'local' in groups:
        for name in names: x['observance_'+name] = rows.local_observance_name.eq(name).astype(int)
    return x

def predict(bundle, rows):
    x = matrix(rows,bundle['groups'],bundle['names'])
    assert list(x.columns) == bundle['columns']
    return np.maximum(0,bundle['model'].predict(x))

def forecast_grid(issue_date):
    """Tomorrow through day 7, including 23/25-hour days across clock changes."""
    midnight = pd.Timestamp(issue_date).tz_localize(ZONE)
    start = midnight + pd.DateOffset(days=1)
    end = start + pd.DateOffset(days=7)
    hours = pd.date_range(start,end,freq='h',inclusive='left')
    grid = pd.MultiIndex.from_product([hours.tz_convert('UTC'),list(SITES)],names=KEY).to_frame(index=False)
    grid['issued_at'] = pd.Timestamp(str(midnight.date())+' 05:00',tz=ZONE)
    grid['lead_day'] = (grid.timestamp.dt.tz_convert(ZONE).dt.tz_localize(None).dt.normalize()-midnight.tz_localize(None)).dt.days
    return grid


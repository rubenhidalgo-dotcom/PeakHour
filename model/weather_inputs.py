"""Historical site-weather observations and the issue-specific weather input for a live export."""
import numpy as np
import pandas as pd
from forecast import DATA, KEY

RAW_WEATHER = 'raw/hystreet_fussgaengerfrequenzen_seit2021.csv'
CONDITIONS = ('clear', 'partly-cloudy', 'cloudy', 'rain', 'snow', 'fog', 'wind')

def clean_weather(frame):
    frame = frame.copy()
    frame['temperature'] = pd.to_numeric(frame.temperature, errors='raise').replace([np.inf,-np.inf], np.nan)
    frame['weather_condition'] = (frame.weather_condition.astype('string').str.strip().str.lower()
                                  .str.replace(r'-(day|night)$', '', regex=True))
    unfamiliar = set(frame.weather_condition.dropna()) - set(CONDITIONS)
    if unfamiliar:
        raise ValueError(f'Unmapped weather conditions: {sorted(unfamiliar)}')
    return frame

def observed_weather(rows):
    weather = pd.read_csv(DATA/RAW_WEATHER, usecols=KEY + ['temperature','weather_condition'])
    weather['timestamp'] = pd.to_datetime(weather.timestamp, utc=True)
    weather = weather.drop_duplicates()
    merged = rows.merge(clean_weather(weather), on=KEY, how='left', validate='many_to_one')
    if merged[['temperature','weather_condition']].isna().any().any():
        raise ValueError('Missing observed City weather for a requested site-hour.')
    return merged

def forecast_weather(grid):
    """Load one Zürich forecast available by the manager's issue, repeated across the three sites."""
    date = grid.issued_at.iloc[0].strftime('%Y-%m-%d')
    path = DATA/'meteoswiss'/f'{date}.csv'
    if not path.is_file():
        raise FileNotFoundError(f'Provide the hourly MeteoSwiss forecast for Zürich in {path}')
    weather = pd.read_csv(path, usecols=['timestamp','available_at','temperature','weather_condition'])
    for col in ('timestamp','available_at'):
        if not weather[col].astype(str).str.contains(r'(?:Z|[+-]\d{2}:\d{2})$').all():
            raise ValueError(f'{col} requires explicit time zone offsets.')
        weather[col] = pd.to_datetime(weather[col],utc=True)
    if weather.available_at.gt(grid.issued_at.iloc[0]).any():
        raise ValueError('This forecast became available after the 05:00 issue.')
    merged = grid.merge(clean_weather(weather),on='timestamp',how='left',validate='many_to_one')
    if merged[['temperature','weather_condition']].isna().any().any():
        raise ValueError('MeteoSwiss export requires temperature and a mapped condition for every target hour.')
    return merged

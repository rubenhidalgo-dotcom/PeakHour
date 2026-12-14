"""Site-hour features, issue-time availability, forecast grids and common error metrics."""
from pathlib import Path
import os
import hashlib
import json
import joblib
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'data'
OUT = ROOT / os.environ.get('PEAKHOUR_OUTPUT_DIR','outputs')
ZONE = 'Europe/Zurich'
SITES = {329: 'Mitte', 330: 'Süd', 331: 'Nord'}
KEY = ['timestamp', 'location_id']
START = {'validation':'2025-01-01', 'test':'2025-10-01'}
END = {'validation':'2025-09-30', 'test':'2026-10-02'}
DELAY_HOURS = 0  # Assumed publication delay after the end of the measurement hour.
GROUPS = ('school','public','local')
def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def observations(phase):
    rows = pd.read_csv(DATA / f'{phase}.csv.gz')
    rows['timestamp'] = pd.to_datetime(rows.timestamp, utc=True)
    assert not rows.duplicated(KEY).any() and rows.target_count.notna().all()
    return rows

def calendar(rows):
    """UTC identifies the hour uniquely. Zurich time identifies its calendar date."""
    rows = rows.copy()
    t = rows.timestamp.dt.tz_convert(ZONE)
    rows['date'] = t.dt.strftime('%Y-%m-%d')
    rows['hour'], rows['weekday'] = t.dt.hour, t.dt.weekday
    rows['month'], rows['day_of_year'] = t.dt.month, t.dt.dayofyear
    rows['weekend'] = (rows.weekday >= 5).astype(int)
    for filename in ['zurich_school_vacations.csv','zurich_public_holidays.csv','zurich_local_observances.csv']:
        path = DATA / filename
        c = pd.read_csv(path)
        flag = next(k for k in c if k.startswith('is_'))
        rows = rows.merge(c,on='date',how='left',validate='many_to_one')
        if not rows[flag].isin([0,1]).all():
            raise ValueError(f'Missing or invalid dates in {path.name}. Extend the dated calendar first.')
    return rows

def matrix(rows, groups, names):
    x = rows[['hour','weekday','month','day_of_year','weekend']].copy()
    for site in SITES:
        x[f'site_{site}'] = rows.location_id.eq(site).astype(int)
    if 'weather' in groups:
        from weather_inputs import CONDITIONS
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

def evaluation_cases(phase, train, targets, history):
    """Build the full grid first, so missing sensor hours remain in the coverage denominator."""
    first = max(pd.Timestamp(START[phase])-pd.Timedelta(days=1),pd.Timestamp('2025-01-01'))
    last = pd.Timestamp(END[phase])-pd.Timedelta(days=7)
    frame = pd.concat([forecast_grid(d) for d in pd.date_range(first,last)],ignore_index=True)
    frame = frame.merge(targets[KEY+['target_count']],on=KEY,how='left',validate='many_to_one')
    times = frame.timestamp.dt.tz_convert(ZONE)
    frame['hour'], frame['weekday'] = times.dt.hour, times.dt.weekday
    frame = frame.loc[frame.hour.between(5,22)].copy()
    means = train.groupby(['location_id','weekday','hour']).target_count.mean().rename('historical_average')
    frame = frame.join(means,on=['location_id','weekday','hour'])
    frame['historical_average'] = frame.historical_average.fillna(frame.location_id.map(train.groupby('location_id').target_count.mean()))
    lag = frame.timestamp.dt.tz_convert(ZONE).dt.tz_localize(None) - pd.Timedelta(days=7)
    lag = lag.dt.tz_localize(ZONE,ambiguous='NaT',nonexistent='NaT').dt.tz_convert('UTC')
    lookup = history.set_index(KEY).target_count
    ref = pd.Series(lookup.reindex(pd.MultiIndex.from_arrays([lag,frame.location_id])).to_numpy(),index=frame.index)
    available = ref.notna() & ((lag+pd.Timedelta(hours=1+DELAY_HOURS)) <= frame.issued_at)
    frame['last_week'] = ref.where(available,frame.historical_average)
    frame['last_week_fallback'] = ~available
    frame['site'] = frame.location_id.map(SITES)
    return frame

def report(cases, methods, folder):
    folder.mkdir(parents=True,exist_ok=True)
    records = []
    for grouping in [[],['site'],['lead_day'],['site','lead_day']]:
        batches = cases.groupby(grouping) if grouping else [((),cases)]
        for group,part in batches:
            group = group if isinstance(group,tuple) else (group,)
            scored = part.loc[part.target_count.notna()]
            for method in methods:
                err = scored[method]-scored.target_count
                assert err.notna().all()
                records.append(dict(scope='+'.join(grouping) or 'overall',**dict(zip(grouping,group)),
                    method=method,expected=len(part),scored=len(scored),coverage=len(scored)/len(part),
                    MAE=err.abs().mean(),RMSE=np.sqrt(err.pow(2).mean())))
    scores = pd.DataFrame(records)
    scores.to_csv(folder/'scores.csv',index=False)
    return scores.loc[scores.scope.eq('overall'),['method','scored','coverage','MAE','RMSE']].sort_values('MAE')

def model_path(name):
    return OUT/'05_fit'/'models'/(name+'.joblib')

def lag_features(rows, history):
    """Same local hour two weeks earlier; ambiguous or unavailable readings stay missing."""
    local = rows.timestamp.dt.tz_convert(ZONE).dt.tz_localize(None)
    past = (local - pd.Timedelta(days=14)).dt.tz_localize(ZONE, ambiguous='NaT', nonexistent='NaT').dt.tz_convert('UTC')
    lookup = history.set_index(KEY).target_count
    counts = lookup.reindex(pd.MultiIndex.from_arrays([past, rows.location_id])).to_numpy()
    # Training site-hours are shared across leads. Require availability even at the earliest issue (day seven).
    earliest = (local.dt.normalize()-pd.Timedelta(days=7)+pd.Timedelta(hours=5)).dt.tz_localize(ZONE)
    cutoff = rows['issued_at'] if 'issued_at' in rows else earliest
    return rows.assign(lag14_count=np.where(past + pd.Timedelta(hours=1+DELAY_HOURS) <= cutoff, counts, np.nan))

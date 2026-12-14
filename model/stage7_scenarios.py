"""Translate the validation-selected street model into three synthetic shop profiles."""
import json
from dateutil.easter import easter
from weather_inputs import observed_weather, forecast_weather
import joblib
import numpy as np
import pandas as pd
from forecast import DATA, OUT, ROOT, ZONE, calendar, observations, forecast_grid, predict, model_path, digest

STORES = {
    'spruengli': ('Sprüngli · Bahnhofstrasse 67', 330),
    'coop_city': ('Coop City', 329),
    'swatch': ('Swatch Store', 331),
}

def selected():
    folder = OUT/'06_validation'
    choice = json.loads((folder/'selection.json').read_text())
    if digest(folder/'scores.csv') != choice['scores_sha256']:
        raise ValueError('Validation scores changed since selection.')
    return choice['model']

def build_reference():
    train = calendar(observations('train'))
    refs = []
    for key, (store, site) in STORES.items():
        raw = pd.read_csv(DATA/'raw'/f'synthetic_{key}.csv',usecols=['date','weekday','hour','popular_times_baseline'])
        profile = raw.loc[raw.date.between(train.date.min(),train.date.max()) & raw.weekday.lt(6)]
        profile = profile.groupby(['weekday','hour']).popular_times_baseline.median().reset_index()
        counts = train.loc[train.location_id.eq(site)].merge(profile,on=['weekday','hour'])
        counts['typical'] = counts.groupby(['weekday','hour']).target_count.transform('median')
        if counts.typical.le(0).any():
            raise ValueError(f'Invalid typical count for {store}')
        cfg = json.loads((ROOT/'config.json').read_text())
        ratio = (counts.target_count/counts.typical).clip(cfg['street_ratio_floor'],cfg['street_ratio_ceiling'])
        scale = (counts.popular_times_baseline * ratio.pow(cfg['street_elasticity'])).quantile(.999)
        refs.append(counts[['weekday','hour','typical','popular_times_baseline']].drop_duplicates().assign(
            store_key=key,store=store,location_id=site,scale=scale))
    return pd.concat(refs,ignore_index=True)

def project(grid, reference):
    cfg = json.loads((ROOT/'config.json').read_text())
    opening = pd.read_csv(DATA/'opening_hours.csv')
    special = pd.read_csv(DATA/'special_hours.csv')
    rows = grid.merge(reference[['store_key','store','location_id']].drop_duplicates(),on='location_id',validate='many_to_one')
    rows = rows.merge(opening,on=['store','weekday'],how='left',validate='many_to_one')
    closed = rows.is_public_holiday.eq(1) | rows.local_observance_name.eq('Berchtoldstag')
    rows.loc[closed,['opens','closes']] = np.nan
    for entry in special.itertuples():
        rows.loc[rows.store.eq(entry.store) & rows.date.eq(entry.date), ['opens','closes']] = [entry.opens,entry.closes]
    rows = rows.loc[rows.hour.ge(rows.opens) & rows.hour.lt(rows.closes)].copy()
    rows['profile_day'] = rows.weekday.clip(upper=5)
    rows = rows.merge(reference.rename(columns={'weekday':'profile_day'}),
                      on=['store_key','store','location_id','profile_day','hour'],how='left',validate='many_to_one')
    ratio = (rows.street_prediction/rows.typical).clip(cfg['street_ratio_floor'],cfg['street_ratio_ceiling'])
    base = 100*rows.popular_times_baseline*ratio.pow(cfg['street_elasticity'])/rows.scale
    days = pd.to_datetime(rows.date).dt.date.map(lambda d:(easter(d.year)-d).days)
    parts = [rows.assign(assumed_uplift_pct=0,store_index=base.clip(0,100))]
    for uplift in [15,35]:
        idx = rows.store_key.eq('spruengli')
        parts.append(rows.loc[idx].assign(assumed_uplift_pct=uplift,
             store_index=(base[idx]*(1+days[idx].between(1,14)*uplift/100)).clip(0,100)))
    return pd.concat(parts,ignore_index=True)

def windows(rows):
    records = []
    for (store, uplift, date), day in rows.dropna(subset=['store_index']).groupby(['store_key','assumed_uplift_pct','date']):
        day = day.sort_values('timestamp')
        for i in range(len(day)-2):
            slot = day.iloc[i:i+3]
            if slot.timestamp.iloc[-1]-slot.timestamp.iloc[0] == pd.Timedelta(hours=2):
                records.append(dict(store_key=store,uplift_pct=uplift,date=date,start_hour=int(slot.hour.iloc[0]),
                                    end_hour_exclusive=int(slot.hour.iloc[-1]+1),mean_index=slot.store_index.mean()))
    result = pd.DataFrame(records,columns=['store_key','uplift_pct','date','start_hour','end_hour_exclusive','mean_index'])
    group = result.groupby(['store_key','uplift_pct']).mean_index
    result['busiest'] = result.mean_index.eq(group.transform('max'))
    result['quietest'] = result.mean_index.eq(group.transform('min'))
    return result

def street_grid(issue, bundle, historical=False):
    grid = calendar(forecast_grid(issue))
    grid = observed_weather(grid) if historical else forecast_weather(grid)
    grid['timestamp_local'] = grid.timestamp.dt.tz_convert(ZONE)
    grid['street_prediction'] = predict(bundle,grid)
    return grid

def main():
    folder = OUT/'07_scenarios'
    folder.mkdir(parents=True,exist_ok=True)
    ref = build_reference()
    ref.to_csv(folder/'store_reference.csv',index=False)
    config = json.loads((ROOT/'config.json').read_text())
    grid = street_grid(config['scenario_issue_date'],joblib.load(model_path(selected())), historical=True)
    scenarios = project(grid,ref)
    scenarios.to_csv(folder/'hourly_scenarios.csv',index=False)
    windows(scenarios).to_csv(folder/'three_hour_windows.csv',index=False)
    print(scenarios.groupby('store_key').size())

if __name__ == '__main__':
    main()

"""Recalculate the tables from individual forecasts and check the exported shop windows."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
METHODS = ['historical_average', 'last_week', 'linear', 'decision_tree', 'knn', 'mlp', 'gradient_boosting']
SHOPS = {'spruengli': ('Sprüngli', 'Süd'), 'coop_city': ('Coop City', 'Mitte'), 'swatch': ('Swatch', 'Nord')}
KEYS = ['timestamp', 'location_id']


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check_choice(folder):
    """Validate the selection rule independently of any test result."""
    validation = folder / '06_validation'
    table = validation / 'scores.csv'
    choice = read(validation / 'selection.json')
    require(hashlib.sha256(table.read_bytes()).hexdigest() == choice['scores_sha256'], 'Validation scores changed')
    scores = pd.read_csv(table)
    candidates = scores[(scores.scope == 'overall') & scores.method.isin(METHODS[3:])]
    require(set(candidates.method) == set(METHODS[3:]), 'Candidate list differs')
    winner = candidates.sort_values(['MAE', 'RMSE', 'method']).iloc[0].method
    record = read(folder / '05_fit/training_record.json')
    binary = folder / '08_final/street_model.joblib'
    require(winner == choice['model'] == read(folder / '08_final/test_complete.json')['selected'],
            'Selection and test record disagree')
    require(hashlib.sha256(binary.read_bytes()).hexdigest() == record['models'][winner],
            'The exported model differs from the validation winner')
    return winner


def statistics(rows):
    """Errors use identical eligible targets across the seven methods."""
    valid = rows.dropna(subset=['target_count'])
    require(not valid.empty and np.isfinite(valid[METHODS]).all().all(), 'Missing prediction or empty group')
    errors = valid[METHODS].subtract(valid.target_count, axis=0)
    return dict(expected=len(rows), n=len(valid), unique=len(valid.drop_duplicates(KEYS)),
                days=int(valid.date.nunique()), mae=errors.abs().mean().tolist(),
                rmse=(errors.pow(2).mean() ** .5).tolist())


def check_tables(frame, path):
    """Reconcile every reported site, lead day, site-by-lead and overall result."""
    scores = pd.read_csv(path)
    checked = 0
    for columns in ([], ['site'], ['lead_day'], ['site', 'lead_day']):
        scope = '+'.join(columns) or 'overall'
        groups = frame.groupby(columns) if columns else [((), frame)]
        for values, part in groups:
            actual = statistics(part)
            published = scores[scores.scope == scope]
            for col, value in zip(columns, values if isinstance(values, tuple) else (values,)):
                published = published[published[col] == value]
            p = published.set_index('method').loc[METHODS]
            require((p.expected == actual['expected']).all() and (p.scored == actual['n']).all(),
                    f'Coverage mismatch in {scope}')
            for metric in ['MAE', 'RMSE']:
                np.testing.assert_allclose(p[metric], actual[metric.lower()], rtol=1e-10, atol=1e-8)
            checked += len(p)
    require(checked == len(scores), 'Unexpected score rows')
    print('Recomputed', checked, 'rows of MAE and RMSE from', path.parent.name)
    return scores


def evaluate(folder, reference):
    winner = check_choice(folder)
    groups, differences = {}, []
    for stage, filename in [('06_validation', 'forecast_cases.csv.gz'), ('08_final', 'test_forecasts.csv.gz')]:
        frame = pd.read_csv(folder / stage / filename, low_memory=False)
        require(not frame.duplicated(['issued_at', *KEYS]).any(), 'Duplicate forecast case')
        scores = check_tables(frame, folder / stage / 'scores.csv')
        previous = pd.read_csv(reference / stage / 'scores.csv')
        keys = ['scope','method','site','lead_day']
        joined = scores.merge(previous, on=keys, suffixes=('', '_saved'), validate='one_to_one')
        require(len(joined) == len(scores) == len(previous), 'Unmatched score rows')
        for col in ('scored', 'expected'):
            require((joined[col] == joined[col + '_saved']).all(), 'Different case counts')
        for metric in ['MAE', 'RMSE']:
            joined[metric + '_delta'] = joined[metric] - joined[metric + '_saved']
        differences.append(joined.assign(stage=stage))
        groups['Validation' if stage == '06_validation' else 'All test cases'] = statistics(frame)
    # The loop ends with the test period. Subsets overlap and do not change selection.
    test = frame.dropna(subset=['target_count'])
    for site in ('Nord', 'Mitte', 'Süd'):
        groups[site] = statistics(frame[frame.site == site])
    for weather, rows in frame.groupby('weather_condition'):
        if rows.target_count.notna().any():
            groups[weather.capitalize()] = statistics(rows)
    groups['Holidays & observances'] = statistics(frame[(frame.is_public_holiday == 1) |
                                                        (frame.is_local_observance == 1)])
    groups['School holidays'] = statistics(frame[frame.is_school_vacation == 1])
    for lead, rows in frame.groupby('lead_day'):
        groups[f'Day {int(lead)}'] = statistics(rows)
    worst = test.loc[(test[winner] - test.target_count).abs().idxmax()]
    example = dict(site=worst.site, date=worst.date, hour=int(worst.hour),
                   forecast=float(worst[winner]), observed=int(worst.target_count),
                   conditions=worst.weather_condition,
                   repeats=int(((test.timestamp == worst.timestamp) & (test.location_id == worst.location_id)).sum()))
    delta = pd.concat(differences, ignore_index=True)
    changed = (delta.MAE.round(2) != delta.MAE_saved.round(2)) | (delta.RMSE.round(2) != delta.RMSE_saved.round(2))
    print('Validation winner:', winner, '| score rows differing at 2 decimals:', int(changed.sum()))
    if folder != reference:
        delta.to_csv(folder / 'comparison.csv', index=False)
        table = [dict(group=name, method=method, scored=g['n'], distinct_site_hours=g['unique'],
                      MAE=g['mae'][i], RMSE=g['rmse'][i]) for name,g in groups.items()
                 for i, method in enumerate(METHODS)]
        pd.DataFrame(table).to_csv(folder / 'case_breakdown.csv', index=False)
    return dict(groups=groups, winner=winner, worst=example, changed=int(changed.sum()),
                fallback=int(test.last_week_fallback.sum()), saved=folder == reference)


def planner(folder):
    export = folder / '08_final/website_2026-11-23'
    street = pd.read_csv(export / 'street.csv')
    weather = pd.read_csv(export / 'weather_used.csv')
    grid = street.merge(weather, on=KEYS, validate='one_to_one')
    require(len(grid) == len(street) == len(weather) == 504, 'Expected 7 × 24 × 3 exported hours')
    require((pd.to_datetime(grid.available_at, utc=True) <= pd.to_datetime(grid.issued_at, utc=True)).all(),
            'Weather arrived after issue time')
    windows = pd.read_csv(export / 'three_hour_windows.csv')
    shops = {}
    for key, (label, site) in SHOPS.items():
        shop = pd.read_csv(export / f'{key}_scenarios.csv')
        base = shop[shop.assumed_uplift_pct == 0]
        rows = grid[grid.site == site].merge(base, on=['timestamp_local','issued_at'], how='left',
                                              validate='one_to_one')
        rows['date'] = rows.timestamp_local.str[:10]
        rows['hour'] = rows.timestamp_local.str[11:13].astype(int)
        days = {}
        for date, day in rows.groupby('date'):
            day = day.sort_values('hour')
            require(day.hour.tolist() == list(range(24)), 'Incomplete week')
            options = windows[(windows.store_key == key) & (windows.date == date) & (windows.uplift_pct == 0)]
            slots = []
            for option in options.itertuples():
                block = day[(day.hour >= option.start_hour) & (day.hour < option.end_hour_exclusive)]
                require(len(block) == 3 and block.store_index.notna().all(), 'Incomplete opening window')
                require(abs(block.store_index.mean() - option.mean_index) < 1e-8, 'Inconsistent shop index')
                slots.append([int(option.start_hour), float(option.mean_index), float(block.street_prediction.sum())])
            ticks = [[int(r.hour), float(r.street_prediction), None if pd.isna(r.store_index) else float(r.store_index),
                      str(r.weather_condition), float(r.temperature)] for r in day.itertuples()]
            days[date] = dict(slots=slots, hours=ticks)
        shops[key] = dict(label=label, site=site, days=days)
    return shops


def write_summary(folder, reference, report):
    """Build the review tab from the completed run, with the saved run as a comparison."""
    labels = ['Historical mean', 'Last week', 'Linear regression', 'Decision tree',
              'Nearest neighbours', 'Neural network', 'Gradient boosting']
    chosen = METHODS.index(report['winner'])
    groups = report['groups']
    val, test = groups['Validation'], groups['All test cases']
    delta = pd.read_csv(folder / 'comparison.csv', float_precision='round_trip')
    exact = (delta.MAE_delta == 0) & (delta.RMSE_delta == 0)
    same_model = ((folder / '08_final/street_model.joblib').read_bytes() ==
                  (reference / '08_final/street_model.joblib').read_bytes())
    lines = [
        '# PeakHour results',
        '',
        f'Validation selected the {labels[chosen].lower()} with a mean absolute error '
        f'of {val["mae"][chosen]:,.2f} pedestrians per hour.',
        '',
        f'On the historical test, the average absolute error was {test["mae"][chosen]:,.2f} '
        f'for the selected model and {test["mae"][0]:,.2f} for the historical mean. '
        f'We scored {test["n"]:,} of {test["expected"]:,} forecast cases.',
        '',
        '## All seven methods',
        '',
        '    Method                  Validation MAE    Test MAE   Test RMSE'
    ]
    for i, label in enumerate(labels):
        lines.append(f'    {label:23}{val["mae"][i]:15,.2f}{test["mae"][i]:12,.2f}'
                     f'{test["rmse"][i]:12,.2f}')
    lines += [
        '',
        'MAE measures the average absolute error. RMSE gives greater weight to large errors.',
        'Both use pedestrians per hour at one sensor. Smaller values indicate better predictions.',
        '',
        '## Where the selected model struggled',
        '',
        '    Test group                    Cases    Mean MAE   Model MAE'
    ]
    for name in ('Nord', 'Mitte', 'Süd', 'Rain', 'Snow', 'Fog', 'Holidays & observances'):
        if name in groups:
            g = groups[name]
            lines.append(f'    {name:25}{g["n"]:10,}{g["mae"][0]:12,.2f}{g["mae"][chosen]:12,.2f}')
    worst = report['worst']
    date = pd.Timestamp(worst['date']).strftime('%d %B %Y').lstrip('0')
    lines += [
        '',
        f'The largest miss was at {worst["site"]} on {date} at {worst["hour"]:02d}:00 '
        f'Zürich time. The model predicted {worst["forecast"]:,.0f} pedestrians. '
        f'The sensor recorded {worst["observed"]:,}.',
        '',
        'The historical comparison uses observed weather. Live accuracy and actual shop visits '
        'require separate measurement.',
        '',
        '## Comparison with the saved run of 27 November 2026',
        '',
        f'{int(exact.sum()):,} of {len(delta):,} score rows match both saved metrics exactly. '
        f'{report["changed"]:,} rows differ at two decimal places.',
        '',
        ('The selected model file matches the saved model byte for byte.' if same_model
         else 'The selected model file differs from the saved model. Check the environment and scores.'),
        '',
        'Open comparison.csv in this folder for every score and case_breakdown.csv for the '
        'individual sites, forecast days and conditions. The file review.json contains the '
        'numerical checks and shop windows.',
    ]
    (folder / 'Results.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder', type=Path)
    p.add_argument('reference', type=Path)
    args = p.parse_args()
    folder, reference = args.folder.resolve(), args.reference.resolve()
    report = evaluate(folder, reference)
    report['shops'] = planner(folder)
    if folder != reference:
        target = folder / 'review.json'
        target.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
        write_summary(folder, reference, report)
    print('Checked 504 forecast rows and all three stores.')


if __name__ == '__main__':
    main()

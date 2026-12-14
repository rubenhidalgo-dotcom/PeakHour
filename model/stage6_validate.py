"""Matched rolling-issue predictions. Select only on validation."""
import json
import joblib
import pandas as pd
from forecast import DATA, OUT, calendar, observations, evaluation_cases, report, model_path, predict, digest
from stage4_baselines import linear_predictions
from weather_inputs import observed_weather
from forecast import KEY

def compare(phase, folder):
    train = calendar(observations('train'))
    targets = observations(phase)
    history = [train, observations('validation')]
    if phase == 'test':
        history.append(targets)
    cases = calendar(evaluation_cases(phase, train, targets, pd.concat(history,ignore_index=True)))
    cases['linear'] = linear_predictions(cases)
    record = json.loads((OUT/'05_fit/training_record.json').read_text())
    for name, expected in record['inputs'].items():
        if digest(DATA/name) != expected:
            raise ValueError(f'Changed training input: {name}')
    unique = observed_weather(cases.drop_duplicates(KEY))
    for name, checksum in record['models'].items():
        if digest(model_path(name)) != checksum:
            raise ValueError(f'Changed estimator: {name}')
        unique[name] = predict(joblib.load(model_path(name)), unique)
    cases = cases.merge(unique[KEY+['temperature','weather_condition',*record['models']]], on=KEY, validate='many_to_one')
    scores = report(cases,['historical_average','last_week','linear',*record['models']],folder)
    outfile = 'forecast_cases.csv.gz' if phase == 'validation' else 'test_forecasts.csv.gz'
    cases.to_csv(folder/outfile,index=False)
    print(scores.round(2).to_string(index=False))
    return scores.loc[scores.method.isin(record['models'])].sort_values(['MAE','RMSE','method'])

def main():
    folder = OUT/'06_validation'
    ranked = compare('validation',folder)
    choice = {'model':ranked.iloc[0].method, 'scores_sha256':digest(folder/'scores.csv')}
    (folder/'selection.json').write_text(json.dumps(choice,indent=2))
    return ranked

if __name__ == '__main__':
    main()

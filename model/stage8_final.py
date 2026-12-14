"""Lock the validation winner before scoring the original test period; export all three shop scenarios."""
import argparse
import json
from pathlib import Path
import shutil
import joblib
import pandas as pd
from forecast import ROOT, OUT, DATA, SITES, digest, model_path
from stage6_validate import compare
from stage7_scenarios import selected, street_grid, project, windows, STORES

FOLDER = OUT/'08_final'

def dependencies():
    return [*sorted(ROOT.glob('*.py')), ROOT/'config.json', *sorted(DATA.glob('*.csv*')),
            *sorted((DATA/'raw').glob('synthetic*.csv')), DATA/'raw/hystreet_fussgaengerfrequenzen_seit2021.csv',
            OUT/'03_protocol/protocol.json', OUT/'04_baselines/linear.joblib', OUT/'05_fit/training_record.json',
            *sorted((OUT/'05_fit/models').glob('*.joblib')), OUT/'06_validation/selection.json',
            OUT/'06_validation/scores.csv', OUT/'07_scenarios/store_reference.csv']

def run(action,issue_date=None):
    FOLDER.mkdir(parents=True,exist_ok=True)
    manifest = FOLDER/'freeze.json'
    if action == 'freeze':
        name = selected()
        signature = {str(p.relative_to(ROOT)):digest(p) for p in dependencies()}
        record = dict(model=name,model_sha256=digest(model_path(name)),inputs=signature,
                      features=joblib.load(model_path(name))['columns'],selection='Validation MAE then RMSE',
                      test_period=['2025-10-01','2026-10-02'],weather_features=['temperature','weather_condition'],
                      test_status='Retrospective benchmark. The four models are fixed before Stage 8 scoring. Historical scoring uses measured target-hour weather.')
        if manifest.exists() and json.loads(manifest.read_text()) != record:
            raise ValueError('Different freeze already exists. Run into a clean outputs directory.')
        shutil.copyfile(model_path(name),FOLDER/'street_model.joblib')
        shutil.copyfile(OUT/'07_scenarios/store_reference.csv',FOLDER/'store_reference.csv')
        manifest.write_text(json.dumps(record,indent=2))
        return
    record = json.loads(manifest.read_text())
    for filename,checksum in record['inputs'].items():
        if digest(ROOT/filename) != checksum:
            raise ValueError(f'Frozen dependency changed: {filename}')
    if digest(FOLDER/'street_model.joblib') != record['model_sha256']:
        raise ValueError('Frozen model changed.')
    if action == 'evaluate':
        compare('test',FOLDER)
        scores = pd.read_csv(FOLDER/'scores.csv')
        overall = scores.loc[scores.scope.eq('overall')]
        (FOLDER/'test_complete.json').write_text(json.dumps(dict(selected=record['model'],
            scored=int(overall.scored.iloc[0]),expected=int(overall.expected.iloc[0])),indent=2))
        return
    config = json.loads((ROOT/'config.json').read_text())
    issue = issue_date or config['website_issue_date']
    grid = street_grid(issue, joblib.load(FOLDER/'street_model.joblib'))
    grid['site'] = grid.location_id.map(SITES)
    grid['used_archive'] = True
    folder = FOLDER/('website_'+issue)
    folder.mkdir(exist_ok=True)
    grid[['timestamp','location_id','temperature','weather_condition','available_at']].to_csv(folder/'weather_used.csv',index=False)
    grid[['issued_at','lead_day','timestamp','timestamp_local','site','location_id','street_prediction','used_archive']].to_csv(folder/'street.csv',index=False)
    reference = FOLDER/'store_reference.csv'
    if digest(reference) != record['inputs'][str((OUT/'07_scenarios/store_reference.csv').relative_to(ROOT))]:
        raise ValueError('Frozen store reference changed.')
    scenarios = project(grid,pd.read_csv(reference))
    for key in STORES:
        part = scenarios.loc[scenarios.store_key.eq(key)]
        part[['issued_at','timestamp_local','assumed_uplift_pct','store_index']].to_csv(folder/f'{key}_scenarios.csv',index=False)
    windows(scenarios).to_csv(folder/'three_hour_windows.csv',index=False)
    print(f'Exported {len(grid)} street predictions and {len(scenarios)} shop scenario rows.')

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('action',choices=['freeze','evaluate','export'])
    parser.add_argument('--issue-date')
    args = parser.parse_args()
    run(args.action,args.issue_date)

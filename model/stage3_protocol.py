"""Assign each accepted site-hour to its chronological split and freeze forecast conventions."""
import json
import pandas as pd
from forecast import DATA, OUT, ZONE, START, END, DELAY_HOURS, SITES, digest

def main():
    folder = OUT / '03_protocol'
    folder.mkdir(parents=True,exist_ok=True)
    targets = pd.read_csv(OUT/'02_audit/accepted.csv.gz')
    dates = pd.to_datetime(targets.timestamp,utc=True).dt.tz_convert(ZONE).dt.strftime('%Y-%m-%d')
    periods = {'train':('2022-03-03','2024-12-31'), **{s:(START[s], END[s]) for s in START}}
    counts = {}
    for split,(first,last) in periods.items():
        subset = targets.loc[dates.between(first,last)]
        subset.to_csv(DATA/f'{split}.csv.gz', index=False, compression={'method':'gzip','mtime':0})
        counts[split] = len(subset)
    if sum(counts.values()) != len(targets):
        raise ValueError('Reviewed dates fall outside the agreed protocol.')
    record = dict(periods=periods,counts=counts,sites=SITES,timezone=ZONE,issue='05:00',
                  lead_days=list(range(1,8)),score_hours_local='05:00 through 22:00 inclusive',
                  publication_delay_hours_after_interval_end=DELAY_HOURS,
                  historical_fallback='training site mean',last_week_fallback='historical average',
                  lag14_fallback='native missing value',missing_target='exclude from errors; retain in coverage denominator',
                  sources={p.name:digest(p) for p in sorted((DATA/'raw').iterdir())})
    (folder/'protocol.json').write_text(json.dumps(record,indent=2))
    print(pd.Series(counts,name='valid site-hours').to_string())

if __name__ == '__main__':
    main()

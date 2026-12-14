"""Reconcile sensor quality rules with the project's reviewed list of admissible targets."""
import pandas as pd
from audit_rules import load_source, deduplicate_and_grid, apply_quality_rules, zero_run_review, write_outputs
from forecast import DATA, OUT, KEY, digest

def main():
    folder = OUT / '02_audit'
    raw_path = DATA / 'raw/hystreet_fussgaengerfrequenzen_seit2021.csv'
    raw, checksum = load_source(raw_path)
    grid, duplicates, conflicts = deduplicate_and_grid(raw)
    audited, runs = zero_run_review(apply_quality_rules(grid))
    write_outputs(raw_path, checksum, audited, duplicates, conflicts, runs, folder)
    workbook = DATA / 'raw/reviewed_bahnhofstrasse.xlsx'
    if digest(workbook) != '9f21fbe724cf860ee4ce477f5de80e02acf2c42235a76eb3b1be17de990dd5d3':
        raise ValueError('Reviewed workbook differs from the project snapshot.')
    reviewed = pd.read_excel(workbook, usecols=KEY + ['target_count']).rename(columns={'target_count':'reviewed_count'})
    reviewed['timestamp'] = pd.to_datetime(reviewed.timestamp, utc=True)
    scope = audited.loc[audited.in_model_scope & audited.in_analysis_period,
                        KEY + ['target_count','eligible_model_target','review_long_zero_run','exclusion_reasons']]
    log = scope.merge(reviewed, on=KEY, how='outer', validate='one_to_one', indicator=True)
    accepted = log._merge.eq('both')
    if log._merge.eq('right_only').any() or not log.loc[accepted,'eligible_model_target'].all() or not log.loc[accepted,'target_count'].eq(log.loc[accepted,'reviewed_count']).all():
        raise ValueError('A reviewed target cannot be reconciled with the measured count.')
    log['accepted'] = accepted
    excluded = ~accepted & log.eligible_model_target
    log.loc[excluded, 'exclusion_reasons'] = 'excluded_in_reviewed_workbook'
    log.loc[excluded & log.review_long_zero_run,'exclusion_reasons'] = 'reviewed_long_zero_run'
    log.to_csv(folder/'review_decisions.csv.gz',index=False)
    log.loc[accepted,KEY+['target_count']].sort_values(KEY).to_csv(folder/'accepted.csv.gz', index=False)
    print(f'{accepted.sum():,} reviewed targets reconciled. Exclusion reasons and source flags are in outputs/02_audit.')

if __name__ == '__main__':
    main()

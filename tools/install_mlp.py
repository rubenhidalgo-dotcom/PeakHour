"""Install the frozen MLP from the local run into the PeakHour app and rebuild every model-dependent file.

Run from the root of the PeakHour repository, with the Python environment the MLP was trained in:

    python tools/install_mlp.py --bundle "saved/a366510c3fef/08_final/street_model.joblib"

What it does, in order:
 1. Self-check: re-predicts the current app model on the saved test hours to prove the feature rebuild is exact.
 2. Checks the original MLP and Sprüngli reference and saves it to runtime/street_model.joblib.
 3. Updates runtime/model.json (hash, scikit-learn version, model name).
 4. Rebuilds runtime/replay.csv, test_days.csv.gz, scores.csv (model rows), situation_mae.csv (model column)
    and feature_importance.csv with the MLP.
 5. Updates the expected planner result in app/check_release.py and the version pins in requirements.txt.
 6. Prints the new scores next to the numbers in the presentation.

Only load joblib files you created yourself: loading one runs code from it.
"""
import argparse
import hashlib
import json
import re
import shutil
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path.cwd()
if not (ROOT / "app" / "engine.py").exists():
    sys.exit("Run this from the repository root (the folder that contains app/, runtime/ and data/).")
sys.path.insert(0, str(ROOT / "app"))
import engine  # noqa: E402
from features import CONDITIONS, SITES, ZONE, predict  # noqa: E402

RT = ROOT / "runtime"
METHOD = "selected_given_observed_weather"
SITE_ID = {name: sid for sid, name in SITES.items()}
GROUPS = ["weather", "school", "public", "local"]
NAMES = ["Berchtoldstag", "Knabenschiessen", "Sechseläuten"]
FIRST_ISSUE, LAST_ISSUE = pd.Timestamp("2025-09-30"), pd.Timestamp("2026-09-25")
DECK = {"overall MAE": 291.23, "overall RMSE": 505.46, "Nord MAE": 338.41, "Mitte MAE": 296.06,
        "Süd MAE": 238.84, "holidays/observances MAE": 400.36, "rain MAE (all rain hours)": 345.28}


def find_estimator(obj):
    if hasattr(obj, "predict"):
        return obj, list(getattr(obj, "feature_names_in_", []))
    if isinstance(obj, dict):
        print("  Keys in your bundle:", list(obj))
        est = next((obj[k] for k in ("model", "estimator", "pipeline", "regressor", "fitted") if k in obj), None)
        if est is None:
            est = next((v for v in obj.values() if hasattr(v, "predict")), None)
        cols = next((list(obj[k]) for k in ("columns", "feature_names", "features", "feature_order") if k in obj), [])
        if est is not None:
            return est, cols
    sys.exit("Could not find a fitted model with .predict() inside the bundle. Send the printed keys to Claude.")


def test_rows():
    """Every scored test sensor-hour, rebuilt with the same inputs the app uses."""
    days = pd.read_csv(RT / "test_days.csv.gz")
    feats = pd.read_csv(ROOT / "data" / "features.csv",
                        usecols=["timestamp", "date", "hour", "site", "temperature", "weather_condition"])
    feats = feats.drop_duplicates(["date", "hour", "site"])
    rows = days.merge(feats, on=["date", "hour", "site"], how="left", validate="one_to_one")
    # A few hours lack a row for one site; weather and time are city-wide, so take them from another site.
    city = feats.drop_duplicates(["date", "hour"]).set_index(["date", "hour"])
    gap = rows.timestamp.isna()
    for col in ("timestamp", "temperature", "weather_condition"):
        rows.loc[gap, col] = city[col].reindex(pd.MultiIndex.from_frame(rows.loc[gap, ["date", "hour"]])).to_numpy()
    if rows.timestamp.isna().any():
        sys.exit(f"{rows.timestamp.isna().sum()} test hours are missing from data/features.csv.")
    rows["timestamp"] = pd.to_datetime(rows.timestamp, utc=True)
    rows["weather_condition"] = rows.weather_condition.str.replace(r"-(day|night)$", "", regex=True)
    # The later website CSV differs from the frozen City weather on three dates.
    keys = ["date", "hour", "site"]
    corrections = pd.read_csv(ROOT / "tools/frozen_weather_corrections.csv").set_index(keys)
    rows = rows.set_index(keys)
    assert corrections.index.is_unique and corrections.index.isin(rows.index).all()
    rows.update(corrections)
    rows = rows.reset_index()
    bad = ~rows.weather_condition.isin(CONDITIONS)
    if bad.any():
        sys.exit(f"Unknown weather symbols: {sorted(rows.weather_condition[bad].unique())}")
    rows["location_id"] = rows.site.map(SITE_ID)
    calendar_rows = engine.add_calendar(rows[["timestamp", "location_id", "temperature", "weather_condition"]])
    return rows, calendar_rows


def scored_cases(days):
    """Expand sensor-hours into the daily 05:00 issues and 1-7 day leads that were scored."""
    days = days.assign(date=pd.to_datetime(days.date)).dropna(subset=["target_count"])
    parts = []
    for lead in range(1, 8):
        keep = days.date.between(FIRST_ISSUE + pd.Timedelta(days=lead), LAST_ISSUE + pd.Timedelta(days=lead))
        parts.append(days[keep].assign(lead_day=lead))
    return pd.concat(parts, ignore_index=True)


def metrics(err):
    return err.abs().mean(), float(np.sqrt((err ** 2).mean()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", required=True, help="the MLP street_model.joblib from your local run")
    ap.add_argument("--skip-selfcheck", action="store_true")
    args = ap.parse_args()
    meta = json.loads((RT / "model.json").read_text())

    print("1/6 Rebuilding the test hours from data/features.csv ...")
    days, cal_rows = test_rows()
    if not args.skip_selfcheck:
        old = predict(engine.load_model(), cal_rows)
        gap = np.abs(old - days[METHOD].to_numpy()).max()
        print(f"  Current app model reproduces its saved test predictions to within {gap:.6f} pedestrians.")
        if gap > 0.01:
            sys.exit("  The rebuilt inputs do not match the saved ones. Check the frozen inputs before continuing.")

    print("2/6 Checking the frozen MLP and store reference ...")
    source = Path(args.bundle)
    if hashlib.sha256(source.read_bytes()).hexdigest() != "29da4bc93ef0b47124251d9b69a65e4b30931fbad2e2569a05767f1bc05693ed":
        sys.exit("Expected the frozen MLP from run a366510c3fef.")
    original = joblib.load(source)
    est, cols = find_estimator(original)
    print("  Model type:", type(est).__name__)
    if cols and cols != meta["feature_order"]:
        sys.exit(f"  Feature order differs from runtime/model.json.\n  Bundle: {cols}\n  App:    {meta['feature_order']}")
    ref_path = source.with_name("store_reference.csv")
    if hashlib.sha256(ref_path.read_bytes()).hexdigest() != "debd9aaaf088dc2dbe2cec6147d707161164c6c6f297ccbe438f233430b63f2a":
        sys.exit("Expected the matching stage 7 store reference.")
    ref = pd.read_csv(ref_path).query("store_key == 'spruengli'").sort_values(["weekday", "hour"])
    meta["store_scale"] = ref.scale.unique().item()
    backup = RT / "_backup_local"
    backup.mkdir(exist_ok=True)
    for name in ("street_model.joblib", "model.json", "replay.csv", "test_days.csv.gz", "scores.csv",
                 "situation_mae.csv", "feature_importance.csv", "store_reference.csv", "spruengli_weekly_profile.csv"):
        if not (backup / name).exists():
            shutil.copy2(RT / name, backup / name)
    ref[["weekday", "hour", "typical"]].to_csv(RT / "store_reference.csv", index=False)
    ref[["weekday", "hour", "popular_times_baseline"]].to_csv(RT / "spruengli_weekly_profile.csv", index=False)
    print(f"  Old files copied to {backup.relative_to(ROOT)}")
    # The original already has the app schema. Preserve its exact freeze hash.
    assert set(original["groups"]) == set(GROUPS) and original["names"] == NAMES
    shutil.copyfile(source, RT / "street_model.joblib")
    import sklearn
    meta["model_sha256"] = hashlib.sha256((RT / "street_model.joblib").read_bytes()).hexdigest()
    meta["sklearn_version"] = sklearn.__version__
    meta["config"]["model"] = "mlp_a366510c3fef"
    (RT / "model.json").write_text(json.dumps(meta, indent=2) + "\n")
    engine.load_model.cache_clear()
    engine.META = meta
    model = engine.load_model()

    print("3/6 Predicting the replay day and every test hour with the MLP ...")
    replay = pd.read_csv(RT / "replay.csv")
    replay_rows = replay.assign(timestamp=pd.to_datetime(replay.timestamp, utc=True))
    replay[METHOD] = predict(model, engine.add_calendar(replay_rows))
    replay.to_csv(RT / "replay.csv", index=False)
    days[METHOD] = predict(model, cal_rows)
    out = days[["date", "hour", "site", "target_count", "historical_average", METHOD]]
    out.to_csv(RT / "test_days.csv.gz", index=False, compression="gzip")

    print("4/6 Rebuilding scores ...")
    cases = scored_cases(out)
    scores = pd.read_csv(RT / "scores.csv")
    for i, r in scores[scores.method.eq(METHOD)].iterrows():
        part = cases
        if isinstance(r.site, str):
            part = part[part.site.eq(r.site)]
        if not pd.isna(r.lead_day):
            part = part[part.lead_day.eq(int(r.lead_day))]
        if len(part) != r.scored:
            sys.exit(f"  Case count mismatch in scores.csv row {i}: {len(part)} vs {r.scored}")
        scores.loc[i, ["MAE", "RMSE"]] = metrics(part[METHOD] - part.target_count)
    scores.to_csv(RT / "scores.csv", index=False)
    cal = pd.read_csv(RT / "calendar.csv", parse_dates=["date"])
    weather = days.assign(date=pd.to_datetime(days.date))[["date", "hour", "site", "weather_condition"]]
    cases = cases.merge(weather, on=["date", "hour", "site"]).merge(cal, on="date", how="left")
    event = cases.is_public_holiday.eq(1) | cases.local_observance_name.notna()
    rain = cases.weather_condition.eq("rain")
    sit = pd.read_csv(RT / "situation_mae.csv").set_index("situation")
    for name, mask in [("Events and holidays", event), ("Normal hours", ~event & ~rain), ("Rain", rain & ~event)]:
        sit.loc[name, "PeakHour model"] = (cases[mask][METHOD] - cases[mask].target_count).abs().mean()
    sit.reset_index().to_csv(RT / "situation_mae.csv", index=False)

    print("5/6 Feature importance on 2,000 validation rows (Jan-Sep 2025) ...")
    f = pd.read_csv(ROOT / "data" / "features.csv",
                    usecols=["timestamp", "date", "site", "temperature", "weather_condition", "pedestrians_count"])
    f = f[f.date.between("2025-01-01", "2025-09-30") & f.pedestrians_count.notna()].sample(2000, random_state=42)
    f = f.assign(timestamp=pd.to_datetime(f.timestamp, utc=True), location_id=f.site.map(SITE_ID),
                 weather_condition=f.weather_condition.str.replace(r"-(day|night)$", "", regex=True))
    from features import matrix
    x = matrix(engine.add_calendar(f[["timestamp", "location_id", "temperature", "weather_condition"]]), GROUPS, NAMES)
    y = f.pedestrians_count.to_numpy()
    base = np.abs(np.maximum(0, model["model"].predict(x)) - y).mean()
    rng = np.random.default_rng(42)
    imp = []
    for col in x.columns:
        shuffled = x.copy()
        shuffled[col] = rng.permutation(shuffled[col].to_numpy())
        imp.append((col, np.abs(np.maximum(0, model["model"].predict(shuffled)) - y).mean() - base))
    pd.DataFrame(imp, columns=["Feature", "MAE increase"]).to_csv(RT / "feature_importance.csv", index=False)

    print("6/6 Updating check_release.py and requirements.txt ...")
    rows = engine.run_issue("2026-11-16", pd.read_csv(ROOT / "weather" / "2026-11-16.csv"))
    best = engine.rank_windows(engine.add_index(engine.retail_rows(rows, engine.SPR)), "visitor_index", 3).iloc[0]
    check = (ROOT / "app" / "check_release.py").read_text()
    check = re.sub(r'best\.start == pd\.Timestamp\("[^"]+"', f'best.start == pd.Timestamp("{best.start:%Y-%m-%d %H:%M}"', check)
    check = re.sub(r'best\.end == pd\.Timestamp\("[^"]+"', f'best.end == pd.Timestamp("{best.end:%Y-%m-%d %H:%M}"', check)
    check = re.sub(r"round\(best\.score, 2\) == [0-9.]+", f"round(best.score, 2) == {round(best.score, 2)}", check)
    check = re.sub(r'"DTSTART:\d{8}T\d{6}Z"', f'"DTSTART:{best.start.tz_convert("UTC"):%Y%m%dT%H%M%SZ}"', check)
    (ROOT / "app" / "check_release.py").write_text(check)
    req = (ROOT / "requirements.txt").read_text()
    req = re.sub(r"scikit-learn==[^\n]+", f"scikit-learn=={sklearn.__version__}", req)
    req = re.sub(r"numpy==[^\n]+", f"numpy=={np.__version__}", req)
    req = re.sub(r"joblib==[^\n]+", f"joblib=={joblib.__version__}", req)
    (ROOT / "requirements.txt").write_text(req)
    print(f"  Sprüngli best window for the 16 Nov issue: {best.start:%a %d %b %H:%M}-{best.end:%H:%M}, "
          f"index {best.score:.2f}")
    print(f"  requirements.txt now pins scikit-learn=={sklearn.__version__}, numpy=={np.__version__}, "
          f"joblib=={joblib.__version__}")

    mae, rmse = metrics(cases[METHOD] - cases.target_count)
    site = {s: (g[METHOD] - g.target_count).abs().mean() for s, g in cases.groupby("site")}
    now = {"overall MAE": mae, "overall RMSE": rmse, "Nord MAE": site["Nord"], "Mitte MAE": site["Mitte"],
           "Süd MAE": site["Süd"], "holidays/observances MAE": sit.loc["Events and holidays", "PeakHour model"],
           "rain MAE (all rain hours)": (cases[rain][METHOD] - cases[rain].target_count).abs().mean()}
    print("\nCheck against the presentation:")
    failures = []
    for k, v in DECK.items():
        flag = "OK" if round(now[k], 2) == v else "DIFFERENT"
        if flag != "OK":
            failures.append(k)
        print(f"  {k:28} app {now[k]:8.2f}   slides {v:8.2f}   {flag}")
    miss = days[(days.site == "Mitte") & (days.date == "2026-06-14") & (days.hour == 19)][METHOD].iloc[0]
    if round(miss) != 1297:
        failures.append("Mitte June 14")
    if failures:
        sys.exit(f"Presentation mismatch: {failures}")
    print(f"  Mitte 14 June 2026 19:00     app {miss:8.0f}   slides     1297   OK")
    print("\nDone. Next: python app/check_release.py")


if __name__ == "__main__":
    main()

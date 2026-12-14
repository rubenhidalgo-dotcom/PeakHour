"""City sensor quality rules and immutable-source audit outputs."""

from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd

TIMEZONE = "Europe/Zurich"
EXPECTED_SHA256 = "d7691ab04f0c9e519cf1af2f8d3daa276fd5d02d7504388253bb6da5f41de419"
MODEL_SITES = {329, 330, 331}
MODEL_START = "2022-03-03"
CITY_SOURCE = "https://data.stadt-zuerich.ch/dataset/hystreet_fussgaengerfrequenzen"
API_SOURCE = "https://hystreet.com/openapi/v1/openapi.yaml"

# Date-only source statements: use inclusive Zurich calendar dates, record the
# coarse boundaries, and quarantine contradictory measured rows for review.
# These are NOT evidence that every positive count in the interval is false.
OUTAGE_WINDOWS = pd.DataFrame([
    {"location_id": 331, "start_date": "2022-09-14", "end_date": "2022-12-23",
     "evidence": "City: missing Nord measurements; date-only boundaries", "source": CITY_SOURCE},
    {"location_id": 331, "start_date": "2023-03-03", "end_date": "2023-09-21",
     "evidence": "City: missing Nord measurements due to construction; date-only boundaries", "source": CITY_SOURCE},
])


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_source(path, expected_hash=EXPECTED_SHA256):
    """Read without rewriting; fail rather than audit a different snapshot silently."""
    digest = sha256(path)
    if expected_hash is not None and digest != expected_hash:
        raise ValueError("Source checksum differs from the audited 3 October snapshot.")
    raw = pd.read_csv(path)
    required = {"timestamp", "location_id", "location_name", "pedestrians_count",
                "collection_type", "unverified", "temperature", "weather_condition"}
    if not required.issubset(raw.columns):
        raise ValueError(f"Missing required columns: {required - set(raw.columns)}")
    return raw, digest


def deduplicate_and_grid(raw):
    """One UTC site-hour row; conflicting source rows stay in a separate log.

    Directions and zones are COLUMNS in this export, not separate observations.
    Therefore any non-identical repeated site-hour is unresolved: no automatic
    summing, averaging or choosing a revision. Source row numbers start at 2
    (header is row 1). Missing hours are inserted only between a site's endpoints.
    """
    duplicate_mask = raw.duplicated(keep="first")
    exact_log = raw.loc[duplicate_mask].copy()
    exact_log.insert(0, "source_csv_row", exact_log.index + 2)
    # All exact duplicate copies have a recorded surviving source row.
    grouped_first = raw.groupby(list(raw.columns), dropna=False, sort=False).ngroup()
    first_rows = pd.Series(raw.index + 2, index=raw.index).groupby(grouped_first).transform("first")
    exact_log["kept_source_csv_row"] = first_rows.loc[duplicate_mask].values
    data = raw.loc[~duplicate_mask].copy()
    data.insert(0, "source_csv_row", data.index + 2)
    data["timestamp"] = pd.to_datetime(data["timestamp"], utc=True, errors="raise")
    if data[["timestamp", "location_id", "location_name"]].isna().any().any():
        raise ValueError("Missing site or timestamp: resolve key before preparing.")
    if not data.timestamp.eq(data.timestamp.dt.floor("h")).all():
        raise ValueError("Non-hourly timestamp: resolve resolution before preparing.")
    if data.groupby("location_id").location_name.nunique().gt(1).any():
        raise ValueError("Site naming changed: investigate site identity first.")
    keys = ["location_id", "timestamp"]
    conflicts = data.loc[data.duplicated(keys, keep=False)].copy()
    if not conflicts.empty:
        conflicts["distinct_total_counts"] = conflicts.groupby(keys).pedestrians_count.transform("nunique")
    else:
        conflicts["distinct_total_counts"] = pd.Series(dtype="int64")
    conflict_keys = set(zip(conflicts.location_id, conflicts.timestamp))
    clean = data.loc[~data.duplicated(keys, keep=False)].copy()
    blocks = []
    for site, source_group in data.groupby("location_id", sort=True):
        grid = pd.date_range(source_group.timestamp.min(), source_group.timestamp.max(), freq="h", tz="UTC")
        part = clean.loc[clean.location_id.eq(site)].set_index("timestamp").reindex(grid)
        part.index.name = "timestamp"
        part["location_id"] = site
        part["location_name"] = source_group.location_name.iloc[0]
        part["conflicting_site_hour"] = [(site, stamp) in conflict_keys for stamp in grid]
        part["missing_street_hour"] = part.source_csv_row.isna() & ~part.conflicting_site_hour
        blocks.append(part.reset_index())
    prepared = pd.concat(blocks, ignore_index=True)
    prepared["source_csv_row"] = prepared.source_csv_row.astype("Int64")
    prepared["timestamp_local"] = prepared.timestamp.dt.tz_convert(TIMEZONE)
    return prepared, exact_log, conflicts


def apply_quality_rules(grid, outage_windows=OUTAGE_WINDOWS):
    """Mask uncertain targets, preserve raw counts and all timestamps.

    Unknown collection provenance and unknown flags are quarantined. This does
    not claim that undocumented blank collection_type means a confirmed outage.
    Only verified sensor measurements are eligible labels for this project.
    """
    data = grid.copy()
    data = data.rename(columns={"pedestrians_count": "pedestrians_count_raw"})
    counts = pd.to_numeric(data.pedestrians_count_raw, errors="coerce")
    data["invalid_count"] = counts.isna() | ~np.isfinite(counts) | counts.lt(0) | counts.mod(1).ne(0)
    provenance = data.collection_type.astype("string").str.strip().str.lower()
    data["missing_collection_type"] = provenance.isna() | provenance.eq("").fillna(False)
    data["non_measured_collection"] = provenance.isin(["modeled", "modelled", "mixed"])
    data["unknown_collection_type"] = ~provenance.isin(["measured", "modeled", "modelled", "mixed"]) & ~data.missing_collection_type
    verification = data.unverified.astype("string").str.strip().str.lower()
    data["unverified_estimate"] = verification.eq("true").fillna(False)
    data["unknown_verification_flag"] = ~verification.isin(["true", "false"])

    data["documented_outage_window"] = False
    for window in outage_windows.to_dict("records"):
        start = pd.Timestamp(window["start_date"], tz=TIMEZONE)
        end_exclusive = pd.Timestamp(window["end_date"], tz=TIMEZONE) + pd.DateOffset(days=1)
        data["documented_outage_window"] |= (
            data.location_id.eq(window["location_id"])
            & data.timestamp_local.ge(start) & data.timestamp_local.lt(end_exclusive)
        )
    data["outage_metadata_conflict"] = data.documented_outage_window & provenance.eq("measured").fillna(False)
    # Agreement between components is a useful integrity check. Missing optional
    # components are not zeros and do not invalidate a usable total.
    data["component_mismatch"] = False
    for columns in [
        ["ltr_pedestrians_count", "rtl_pedestrians_count"],
        ["adult_pedestrians_count", "child_pedestrians_count"],
    ]:
        if set(columns).issubset(data.columns):
            values = data[columns].apply(pd.to_numeric, errors="coerce")
            complete = values.notna().all(axis=1)
            data["component_mismatch"] |= complete & values.sum(axis=1).ne(counts)

    rule_columns = ["missing_street_hour", "conflicting_site_hour", "invalid_count",
                    "missing_collection_type", "non_measured_collection", "unknown_collection_type",
                    "unverified_estimate", "unknown_verification_flag", "documented_outage_window",
                    "component_mismatch"]
    data["target_valid"] = ~data[rule_columns].any(axis=1)
    # Float NaN exports as a blank cell. Never replace it with zero.
    data["target_count"] = counts.where(data.target_valid)
    data["exclusion_reasons"] = data[rule_columns].apply(
        lambda row: "|".join(row.index[row.to_numpy(dtype=bool)]), axis=1)
    data["in_model_scope"] = data.location_id.isin(MODEL_SITES)
    data["in_analysis_period"] = data.timestamp_local.ge(pd.Timestamp(MODEL_START, tz=TIMEZONE))
    data["eligible_model_target"] = data.target_valid & data.in_model_scope & data.in_analysis_period
    # An explicit gap remains on the hourly grid. Never drop rows before shifts.
    data["weather_missing"] = data.temperature.isna() | data.weather_condition.isna()
    return data


def zero_run_review(data, minimum_hours=6):
    """Flag long runs of measured zero; do NOT change target eligibility.

    Six hours is a transparent review trigger, not a learned threshold, an
    outage diagnosis, or an exclusion rule. Counts outside runs are retained
    regardless of how low or high they are.
    """
    data = data.copy()
    data["review_long_zero_run"] = False
    runs = []
    for site, group in data.groupby("location_id", sort=True):
        group = group.sort_values("timestamp")
        measured_zero = group.pedestrians_count_raw.eq(0) & group.collection_type.eq("measured")
        run_id = (~measured_zero).cumsum()
        for _, run in group.loc[measured_zero].groupby(run_id[measured_zero]):
            if len(run) >= minimum_hours:
                data.loc[run.index, "review_long_zero_run"] = True
                runs.append({"location_id": site, "location_name": run.location_name.iloc[0],
                             "start_local": run.timestamp_local.iloc[0], "end_local": run.timestamp_local.iloc[-1],
                             "hours": len(run), "valid_targets_retained": int(run.target_valid.sum()),
                             "action": "review_only_no_automatic_exclusion"})
    columns = ["location_id", "location_name", "start_local", "end_local", "hours", "valid_targets_retained", "action"]
    return data, pd.DataFrame(runs, columns=columns)


def summarise(data):
    return data.groupby(["location_id", "location_name"]).agg(
        hours=("timestamp", "size"), missing_hours=("missing_street_hour", "sum"),
        missing_provenance=("missing_collection_type", "sum"),
        conflicting_keys=("conflicting_site_hour", "sum"),
        unverified=("unverified_estimate", "sum"),
        outage_window_hours=("documented_outage_window", "sum"),
        measured_in_outage_window=("outage_metadata_conflict", "sum"),
        valid_targets=("target_valid", "sum"),
        eligible_model_targets=("eligible_model_target", "sum"),
        zero_run_review_hours=("review_long_zero_run", "sum"),
        missing_weather=("weather_missing", "sum"),
    ).reset_index()


def availability_safe_value(value, available_at, issued_at, fallback=np.nan):
    """Generic guard for later weather/lag features.

    Never infer availability from measurement time. Require release/archive
    evidence; absent/unknown availability yields missing. Weather category can
    pass fallback='unknown'. Numeric missing values remain NaN; if a later
    chosen estimator requires imputation, fit that imputer on training only.
    """
    if pd.isna(value) or pd.isna(available_at):
        return fallback
    issue = pd.Timestamp(issued_at)
    release = pd.Timestamp(available_at)
    if issue.tzinfo is None or release.tzinfo is None:
        raise ValueError("Use timezone-aware issue and release timestamps.")
    return value if release <= issue else fallback


def forecast_grid(issued_at):
    """Seven complete local days after the 05:00 issue; DST-safe (167/168/169 hours)."""
    issue = pd.Timestamp(issued_at)
    if issue.tzinfo is None:
        raise ValueError("Issue timestamp must be timezone-aware.")
    issue = issue.tz_convert(TIMEZONE)
    if (issue.hour, issue.minute, issue.second) != (5, 0, 0):
        raise ValueError("This project issues at 05:00 Europe/Zurich.")
    start = issue.normalize() + pd.DateOffset(days=1)
    end = start + pd.DateOffset(days=7)
    return pd.date_range(start, end, freq="h", inclusive="left")


def write_outputs(raw_path, source_hash, data, duplicates, conflicts, zero_runs, output_dir):
    """Write derived files only; verify original hash before and after output."""
    raw_path, output_dir = Path(raw_path), Path(output_dir)
    if sha256(raw_path) != source_hash:
        raise ValueError("Original changed during audit.")
    output_dir.mkdir(parents=True, exist_ok=True)
    if raw_path.resolve().is_relative_to(output_dir.resolve()):
        raise ValueError("The output directory must not contain the raw source.")
    summary = summarise(data)
    files = {
        "prepared_all_sites.csv": data,
        "prepared_bahnhofstrasse.csv": data.loc[data.in_model_scope],
        "site_summary.csv": summary,
        "exact_duplicates_removed.csv": duplicates,
        "unresolved_source_rows.csv": conflicts,
        "zero_runs_for_review.csv": zero_runs,
        "outage_evidence.csv": OUTAGE_WINDOWS,
        "row_audit_log.csv": data[["source_csv_row", "location_id", "timestamp", "timestamp_local",
            "pedestrians_count_raw", "target_count", "target_valid", "eligible_model_target",
            "exclusion_reasons", "outage_metadata_conflict", "review_long_zero_run",
            "weather_missing", "in_model_scope", "in_analysis_period"]],
        "quarantined_hours.csv": data.loc[~data.target_valid],
    }
    # Audit missing target intervals (not just absent source rows).
    intervals = []
    for site, group in data.groupby("location_id"):
        group = group.sort_values("timestamp")
        invalid = ~group.target_valid
        run_id = (~invalid).cumsum()
        for _, run in group.loc[invalid].groupby(run_id[invalid]):
            intervals.append({"location_id": site, "start_local": run.timestamp_local.iloc[0],
                "end_local": run.timestamp_local.iloc[-1], "hours": len(run),
                "reasons_present": "|".join(sorted(set("|".join(run.exclusion_reasons).split("|"))))})
    files["missing_target_intervals.csv"] = pd.DataFrame(intervals,
        columns=["location_id", "start_local", "end_local", "hours", "reasons_present"])
    for name, frame in files.items():
        frame.to_csv(output_dir / name, index=False)
    manifest = {
        "policy_version": "1.0", "audit_date": "2026-11-09",
        "raw_filename": raw_path.name, "raw_sha256": source_hash,
        "raw_bytes": raw_path.stat().st_size,
        "snapshot_download_date": "2026-10-03 (user supplied)",
        "timestamp_range_utc": [str(data.timestamp.min()), str(data.timestamp.max())],
        "timezone": TIMEZONE, "model_start_local": MODEL_START,
        "model_site_ids": sorted(MODEL_SITES), "source_urls": [CITY_SOURCE, API_SOURCE],
        "exact_duplicate_rows_removed": len(duplicates),
        "unresolved_source_rows": len(conflicts),
        "prepared_rows": len(data), "valid_targets_all_sites": int(data.target_valid.sum()),
        "eligible_model_targets": int(data.eligible_model_target.sum()),
        "unknown_semantics": ["Null collection_type is undocumented; no verified sensor provenance, so quarantine."],
        "provisional_decisions": [
            "Inclusive local-date boundaries for city Nord missing periods; measured rows inside quarantined pending clarification.",
            "Verified measured extremes and long zero runs kept without independent outage evidence."],
        "input_policy": "No observed future weather or lags constructed. Require known available_at <= issue time; otherwise missing.",
        "evaluation": "No fitting, tuning or accuracy calculation. Quality exclusions must be identical for every compared model.",
        "outputs_sha256": {name: sha256(output_dir / name) for name in files},
    }
    (output_dir / "audit_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    assert sha256(raw_path) == source_hash, "Raw bytes changed"
    return manifest

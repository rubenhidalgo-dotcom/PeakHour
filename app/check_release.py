"""Offline checks for the frozen model, seed issue, time handling and shop planner."""
import numpy as np
import pandas as pd

from engine import DATA, ROOT, SPR, add_calendar, add_index, calendar_event, load_model, rank_windows, retail_rows, run_issue
from features import ZONE, forecast_grid, predict


def weather_fixture(issue):
    hours = forecast_grid(issue)
    return pd.DataFrame({"timestamp": hours.timestamp.unique(), "available_at": hours.issued_at.iat[0],
                         "temperature": 9., "weather_condition": "rain"})


def main():
    record = pd.read_csv(DATA / "replay.csv", parse_dates=["timestamp"])
    np.testing.assert_allclose(predict(load_model(), add_calendar(record)), record.selected_given_observed_weather)
    weather = pd.read_csv(ROOT / "weather/2026-11-16.csv")
    rows = run_issue("2026-11-16", weather)
    assert len(rows) == 504 and not rows.duplicated(["timestamp", "location_id"]).any()
    shop = add_index(retail_rows(rows, SPR))
    best = rank_windows(shop, "visitor_index", 3).iloc[0]
    assert best.start == pd.Timestamp("2026-11-21 13:00", tz=ZONE)
    assert best.end == pd.Timestamp("2026-11-21 16:00", tz=ZONE)
    assert round(best.score, 2) == 79.49
    demo = run_issue("2026-11-23", pd.read_csv(ROOT / "weather/2026-11-23.csv"))
    tasting = add_index(retail_rows(demo, SPR))
    saturday = tasting.loc[tasting.date.eq("2026-11-28")]
    slot = rank_windows(saturday, "visitor_index", 3).iloc[0]
    assert slot.start == pd.Timestamp("2026-11-28 13:00", tz=ZONE)
    assert slot.end == pd.Timestamp("2026-11-28 16:00", tz=ZONE)
    assert round(slot.score, 2) == 76.10
    print(f"Sprüngli, 28 November: {slot.start:%H:%M}–{slot.end:%H:%M}, {slot.score:.2f}/100")
    after = rank_windows(shop, "visitor_index", 3, earliest=best.start + pd.Timedelta(minutes=1))
    assert after.start.gt(best.start).all()
    assert "DTSTART:20261121T120000Z" in calendar_event(SPR, "Tasting", best.start, best.end)
    for issue, size in [("2026-11-30",504), ("2027-03-22",501), ("2027-10-25",507)]:
        out = run_issue(issue, weather_fixture(issue))
        assert len(out) == size and out.date.nunique() == 7
    sunday = run_issue("2026-11-23", weather_fixture("2026-11-23"))
    open_hours = add_index(retail_rows(sunday, SPR))
    sale = open_hours.loc[open_hours.date.eq("2026-11-29")]
    assert sale.hour.tolist() == list(range(11,18)) and sale.visitor_index.notna().all()
    for invalid in [weather.iloc[:-1], weather.assign(available_at="2026-11-16T06:00:00+01:00")]:
        try:
            run_issue("2026-11-16", invalid)
        except ValueError:
            continue
        raise AssertionError("Invalid weather accepted")
    print("Verified frozen test predictions, seed forecast, planner, calendar export, December and both DST weeks.")


if __name__ == "__main__":
    main()

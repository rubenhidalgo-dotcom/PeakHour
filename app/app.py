"""PeakHour demo app.

Start from the project folder with:  streamlit run app/app.py
"""
import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from engine import (DATA, META, ROOT, SPR, STORES, ZONE, add_calendar, add_index, calendar_event,
                    driver_effects, due_issue, load_model, rank_windows, retail_rows, run_issue)
from features import predict

DISPLAY = json.loads((DATA / "display_stats.json").read_text())


SITES = ["Nord", "Mitte", "Süd"]
SHOP_HOURS = (9, 20)          # evaluation window, same as in the notebooks
WINDOW = 3                    # length of the recommended window in hours

# approximate positions on Bahnhofstrasse (for the map only)
SITE_POS = {"Nord": (47.3762, 8.5397), "Mitte": (47.3722, 8.5389), "Süd": (47.3688, 8.5394)}
STORE_POS = {"Coop City": (47.3733, 8.5381), SPR: (47.3699, 8.5389),
             "Swatch Store": (47.3756, 8.5390)}

ACTIONS = {  # marketing action -> typical duration in hours
    "Tasting / sampling": 3,
    "Flyers and street promotion": 1,
    "Promo stand": 3,
    "In-store event": 4,
}

# PeakHour colours (same as the slide deck), plus a dark variant for the dark-mode switch
THEMES = {
    "light": dict(CREAM="#FAF6EC", GREEN="#2D4634", GOLD="#8A611B", MUTED="#6A5F50", TEXT="#26231F",
                  SURFACE="#FFFFFF", BORDER="#E6DECC", GRID="#E9E2D3"),
    "dark": dict(CREAM="#141C17", GREEN="#8FBF98", GOLD="#E0B054", MUTED="#A99F8C", TEXT="#ECE5D5",
                 SURFACE="#1E2922", BORDER="#2E3B32", GRID="#2C3A31"),
}
DARK = st.session_state.get("dark", False)
globals().update(THEMES["dark" if DARK else "light"])   # CREAM, GREEN, GOLD, ... for the current mode
HERO_PHOTO = Path(__file__).resolve().parent / "static" / "hero.jpg"   # optional photo for the start page
PHOTO_CREDIT = "Unsplash"     # e.g. "Photo: Jane Doe / Unsplash"
LEVEL_COLORS = {"Quiet": "#6B9E78", "Moderate": "#D9A441", "Busy": "#B5523B"}
LEVEL_ICONS = {"Quiet": "🟢", "Moderate": "🟡", "Busy": "🔴"}


# ----------------------------------------------------------------------------------
# Look and feel
# ----------------------------------------------------------------------------------
def logo(size=38, align="flex-end"):
    return f"""
<div style="display:flex;align-items:center;justify-content:{align};gap:10px">
  <svg width="{size}" height="{size}" viewBox="0 0 38 38">
    <rect x="3" y="22" width="6" height="12" rx="2" fill="{GREEN}"/>
    <rect x="12" y="14" width="6" height="20" rx="2" fill="{GREEN}"/>
    <rect x="21" y="4" width="6" height="30" rx="2" fill="{GOLD}"/>
    <rect x="30" y="17" width="6" height="17" rx="2" fill="{GREEN}"/>
  </svg>
  <div style="font-size:{size / 24.5:.2f}rem;font-weight:700;color:{GREEN};letter-spacing:.5px">Peak<span style="color:{GOLD}">Hour</span></div>
</div>"""


def favicon():
    """The logo bars as a small image for the browser tab."""
    from PIL import Image, ImageDraw
    img = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    for x, top, color in [(4, 37, "#2D4634"), (19, 23, "#2D4634"), (34, 6, "#8A611B"), (49, 28, "#2D4634")]:
        draw.rounded_rectangle([x, top, x + 11, 60], radius=3, fill=color)
    return img

def css():
    hero_bg = "linear-gradient(120deg, #2D4634 0%, #3E5E47 55%, #8A611B 140%)"
    if HERO_PHOTO.exists():
        hero_bg = ("linear-gradient(110deg, rgba(31,49,36,.94) 0%, rgba(45,70,52,.80) 45%, "
                   "rgba(45,70,52,.25) 100%), url('app/static/hero.jpg') center / cover")
    style = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Lato:wght@400;700;900&display=swap');
html, body, [class*="css"], .stMarkdown, .stText, button, input, select, textarea {{
  font-family: "Gill Sans Nova", "Gill Sans", "Lato", sans-serif;
}}
h1, h2, h3 {{ color: {GREEN} !important; letter-spacing: .2px; }}
.block-container {{ padding-top: 2.6rem; max-width: 1100px; }}
[data-testid="stMetric"] {{
  background: {SURFACE}; border: 1px solid {BORDER}; border-radius: 14px;
  padding: 14px 18px; box-shadow: 0 2px 10px rgba(45,70,52,.06);
}}
[data-testid="stMetricLabel"] p {{ color: {MUTED} !important; text-transform: uppercase; font-size: .78rem; letter-spacing: 1.2px; }}
[data-testid="stMetricValue"] {{ color: {GREEN}; }}
.hero {{
  background: {hero_bg};
  color: white; border-radius: 22px; padding: 46px 44px; margin-bottom: 26px;
  box-shadow: 0 10px 30px rgba(45,70,52,.25);
}}
.hero h1 {{ color: white !important; font-size: 2.7rem; margin: 0 0 8px 0; line-height: 1.1; }}
.hero p {{ color: white !important; font-size: 1.15rem; opacity: .92; margin: 0; max-width: 640px; }}
.eyebrow {{ text-transform: uppercase; letter-spacing: 2px; font-size: .8rem; color: #E9C77B; font-weight: 700; }}
.kpis {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 16px; }}
.kpi {{ background: {SURFACE}; border-radius: 16px; padding: 20px 22px; border: 1px solid {BORDER};
       box-shadow: 0 2px 12px rgba(45,70,52,.07); height: 100%; }}
.kpi .v {{ font-size: 2.1rem; font-weight: 900; color: {GREEN}; line-height: 1.1; }}
.kpi .l {{ color: {MUTED}; font-size: .95rem; margin-top: 6px; }}
.badge {{ display: inline-flex; align-items: center; gap: 10px; border-radius: 999px; padding: 10px 20px;
         font-weight: 700; font-size: 1.05rem; color: white; }}
.card {{ background: {SURFACE}; border-radius: 16px; padding: 18px 22px; border: 1px solid {BORDER};
        box-shadow: 0 2px 12px rgba(45,70,52,.07); margin-bottom: 12px; }}
.card .t {{ color: {MUTED}; font-size: .8rem; text-transform: uppercase; letter-spacing: 1.2px; }}
.card .b {{ color: {GREEN}; font-size: 1.35rem; font-weight: 700; margin-top: 2px; }}
.why {{ display: flex; flex-wrap: wrap; gap: 10px; margin: 4px 0 6px 0; }}
.chip {{ background: {SURFACE}; border: 1px solid {BORDER}; border-radius: 999px; padding: 8px 16px;
        font-size: .98rem; color: {TEXT}; box-shadow: 0 1px 6px rgba(45,70,52,.06); }}
.chip b.up {{ color: #4F8A5B; }}
.chip b.down {{ color: #B5523B; }}
.footer {{ margin-top: 56px; padding: 26px 4px 8px 4px; border-top: 1px solid {BORDER};
          color: {MUTED}; font-size: .88rem; line-height: 1.6; }}
.footer .cols {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(230px, 1fr)); gap: 22px;
                margin-top: 14px; }}
.footer b {{ color: {TEXT}; }}
.footer a {{ color: {GOLD}; text-decoration: none; }}

/* small animations: content fades in, cards lift on hover */
@keyframes ph-fade {{ from {{ opacity: 0; transform: translateY(10px); }} to {{ opacity: 1; transform: none; }} }}
.hero, .kpi, .card, .badge, .chip, [data-testid="stMetric"], [data-testid="stPlotlyChart"] {{
  animation: ph-fade .6s ease-out both;
}}
.kpi:nth-child(2), .chip:nth-child(2) {{ animation-delay: .1s; }}
.kpi:nth-child(3), .chip:nth-child(3) {{ animation-delay: .2s; }}
.chip:nth-child(4) {{ animation-delay: .3s; }}
.kpi, .card {{ transition: transform .2s ease, box-shadow .2s ease; }}
.kpi:hover, .card:hover {{ transform: translateY(-3px); box-shadow: 0 8px 22px rgba(45,70,52,.14); }}
@media (prefers-reduced-motion: reduce) {{ * {{ animation: none !important; transition: none !important; }} }}

/* phones: smaller title */
@media (max-width: 640px) {{
  .hero {{ padding: 30px 24px; }}
  .hero h1 {{ font-size: 1.9rem; }}
}}
"""
    if DARK:
        style += f"""
.stApp, [data-testid="stAppViewContainer"] {{ background: {CREAM}; color: {TEXT}; }}
[data-testid="stHeader"] {{ background: transparent; }}
.stApp p, .stApp li, .stApp label, [data-testid="stWidgetLabel"] p, [data-testid="stMarkdownContainer"] {{ color: {TEXT}; }}
[data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p {{ color: {MUTED} !important; }}
[data-testid="stMetricValue"] div {{ color: {GREEN}; }}
.stSelectbox [role="group"], .stApp input, [data-testid="stDateInputField"], [data-testid="stDateInputField"] *,
[data-testid="stDateInputCalendarButton"], [data-baseweb="input"] > div, [data-baseweb="select"] > div {{
  background: {SURFACE} !important; color: {TEXT} !important; border-color: {BORDER} !important; }}
.stSelectbox [role="group"] svg, [data-testid="stDateInputCalendarButton"] svg {{ fill: {MUTED}; color: {MUTED}; }}
[role="listbox"], [role="option"], [role="dialog"], [data-baseweb="popover"] > div, [data-baseweb="menu"],
[data-baseweb="calendar"], [data-baseweb="calendar"] * {{ background: {SURFACE} !important; color: {TEXT} !important; }}
[role="option"]:hover, [role="option"][data-focused="true"] {{ background: {BORDER} !important; }}
button[data-variant="segmented_control"], [data-testid="stBaseButton-secondary"], [data-testid="stDownloadButton"] button {{
  background: {SURFACE} !important; color: {TEXT} !important; border-color: {BORDER} !important; }}
button[data-variant="segmented_control"] *, [data-testid="stBaseButton-secondary"] * {{ color: {TEXT} !important; }}
button[data-variant="segmented_control"][aria-checked="true"] {{ background: rgba(224,176,84,.16) !important;
  border-color: {GOLD} !important; }}
button[data-variant="segmented_control"][aria-checked="true"] * {{ color: {GOLD} !important; }}
[data-baseweb="tab-list"] {{ border-color: {BORDER}; }}
[data-baseweb="tab"] p {{ color: {TEXT}; }}
[data-testid="stVerticalBlockBorderWrapper"], [data-testid="stVerticalBlock"][style*="border"] {{ border-color: {BORDER} !important; }}
[data-testid="stAlertContainer"] {{ background: {SURFACE} !important; color: {TEXT} !important; }}
[data-testid="stTable"] table, [data-testid="stTable"] th, [data-testid="stTable"] td {{
  background: {SURFACE} !important; color: {TEXT} !important; border-color: {BORDER} !important; }}
[data-testid="stSliderTickBarMin"], [data-testid="stSliderTickBarMax"], [data-testid="stThumbValue"] {{ color: {MUTED}; }}
"""
    return style + "</style>"


def style_fig(fig, height=330):
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=30, b=10),
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      font=dict(family="Gill Sans, Lato, sans-serif", color=TEXT, size=13),
                      hoverlabel=dict(bgcolor=SURFACE, font_size=13, font_color=TEXT),
                      legend=dict(orientation="h", y=-0.15, x=0, font=dict(color=TEXT)))
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(gridcolor=GRID, zeroline=False)
    return fig


def badge(level, text):
    return (f"<div class='badge' style='background:{LEVEL_COLORS[level]}'>"
            f"{LEVEL_ICONS[level]} {text}</div>")


def kpi(value, label, prefix="", suffix=""):
    """KPI card; the number counts up when the page opens."""
    shown = f"{value:,.0f}".replace(",", "'")
    return (f"<div class='kpi'><div class='v'>{prefix}<span class='count' data-to='{value}'>{shown}</span>"
            f"{suffix}</div><div class='l'>{label}</div></div>")


COUNT_UP_JS = r"""
<script>
(function () {
  function run() {
    document.querySelectorAll('.count:not([data-done])').forEach(function (el) {
      el.dataset.done = '1';
      var to = parseFloat(el.dataset.to), t0 = performance.now();
      function step(t) {
        var p = Math.min(1, (t - t0) / 1400), e = 1 - Math.pow(1 - p, 3);
        el.textContent = Math.round(to * e).toString().replace(/\B(?=(\d{3})+(?!\d))/g, "'");
        if (p < 1) requestAnimationFrame(step);
      }
      requestAnimationFrame(step);
    });
  }
  run(); setTimeout(run, 150);
})();
</script>"""


def day_label(d):
    return d.strftime("%a %d.%m.")


def hour_label(h):
    return f"{h:02d}:00"


# ----------------------------------------------------------------------------------
# Loading models and data (cached, so it only runs once)
# ----------------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def issue_data(day, weather_bytes, model_digest, calendar_digest):
    from io import BytesIO
    return run_issue(day, pd.read_csv(BytesIO(weather_bytes)))


def available_issues(now):
    return sorted((f for f in (ROOT / "weather").glob("????-??-??.csv")
                   if f.stem <= str(due_issue(now))), reverse=True)


def choose_issue(now):
    import hashlib
    paths = available_issues(now)
    if not paths:
        st.error("No published weather issue is available.")
        st.stop()
    selected = paths[0]
    if len(paths) > 1:
        selected = st.sidebar.selectbox("Forecast issue", paths, format_func=lambda p: p.stem)
    for path in paths[paths.index(selected):]:
        try:
            result = issue_data(path.stem, path.read_bytes(), META["model_sha256"],
                                hashlib.sha256((DATA / "calendar.csv").read_bytes()).hexdigest())
            return path.stem, result
        except (ValueError, OSError, KeyError) as err:
            st.warning(f"Issue {path.stem} could not be opened. {err}")
    st.error("No complete forecast could be loaded.")
    st.stop()


def error_caption(site, scores):
    mae = scores.loc[scores.scope.eq("site") & scores.site.eq(site) &
                     scores.method.eq("selected_given_observed_weather"), "MAE"].iloc[0]
    st.caption(f"At {site}, the historical mean absolute error was {mae:,.0f} pedestrians per hour "
               "using observed weather. Forecast weather introduces additional uncertainty.")



def predict_street(day, site, forecast):
    return forecast.loc[forecast.local.dt.date.eq(day) & forecast.site.eq(site)].copy()


def crowd_level(value, key):
    lo, hi = DISPLAY["thresholds"][key]
    return "Quiet" if value < lo else ("Moderate" if value < hi else "Busy")


def best_window(rows, column, length=WINDOW):
    slots = rank_windows(rows, column, min(length, len(rows)))
    if slots.empty:
        return None
    slot = slots.iloc[0]
    return slot.start.hour, slot.end.hour if slot.end.date() == slot.start.date() else 24


def now_hour(day):
    """Current hour if `day` is today, else None."""
    now = pd.Timestamp.now(tz="Europe/Zurich")
    return now.hour if day == now.date() else None


# ----------------------------------------------------------------------------------
# Forecast inputs shown in the original explanation chips.
# ----------------------------------------------------------------------------------
def why_section(day, site, forecast, about):
    rows = predict_street(day, site, forecast)
    rows = rows[rows.hour.between(9, 19)]
    first = rows.iloc[0]
    weather = rows.weather.mode().iat[0]
    events = []
    if first.is_school_vacation:
        events.append("School holidays")
    if first.is_public_holiday:
        events.append("Public holiday")
    if pd.notna(first.local_observance_name):
        events.append(first.local_observance_name)
    labels = {"weekday": f"📅 {day:%A}",
              "weather": f"{WEATHER_ICONS.get(weather, '')} {WEATHER_TEXT.get(weather, weather)}, "
                         f"up to {rows.temperature.max():.0f} °C",
              "season": f"🗓️ {day:%B}", "events": "🎉 " + (", ".join(events) or "No special event")}
    typical, effects = driver_effects(rows)
    chips = ""
    for reason, effect in sorted(effects.items(), key=lambda item: -abs(item[1])):
        arrow, cls = ("▲", "up") if effect >= 0 else ("▼", "down")
        chips += f"<div class='chip'>{labels[reason]} <b class='{cls}'>{arrow} {effect / typical:+.0%}</b></div>"
    st.markdown(f"**Why this forecast?** {about}")
    st.markdown(f"<div class='why'>{chips}</div>", unsafe_allow_html=True)
    st.caption("Compared with the model's average forecast for sampled training conditions at this location "
               "and the same shop hours (09–20). Grouped Shapley values share the difference among the four factors.")


def add_now_line(fig, day, hours):
    h = now_hour(day)
    if h is not None and h in list(hours):
        fig.add_vline(x=hour_label(h), line_width=2, line_dash="dot", line_color=GOLD)
        fig.add_annotation(x=hour_label(h), y=1.06, yref="paper", text="now", showarrow=False,
                           font=dict(color=GOLD, size=12))
    return fig


def store_day_chart(rows, window, day, measure):
    x = [hour_label(h) for h in rows["hour"]]
    in_window = rows.hour.between(window[0], window[1] - 1) if window else pd.Series(False, index=rows.index)
    fig = go.Figure(go.Bar(
        x=x, y=rows[measure], marker_color=[GOLD if w else GREEN for w in in_window],
        marker_line_width=0, hovertemplate="%{x}<br>%{y:,.0f}<extra></extra>"))
    if window:
        fig.add_vrect(x0=hour_label(window[0]), x1=hour_label(window[1] - 1), fillcolor=GOLD, opacity=0.08,
                      line_width=0)
        fig.add_annotation(x=hour_label(window[0]), y=1.07, yref="paper", xanchor="left", showarrow=False,
                           text="★ Best window", font=dict(color=GOLD, size=13))
    fig.update_yaxes(title="Expected busyness (index 0–100)" if measure == "visitor_index" else "Street pedestrians per hour")
    fig.update_traces(marker_cornerradius=6)
    return add_now_line(style_fig(fig), day, rows["hour"])


def week_bars(daily, column, title, fmt):
    fig = go.Figure(go.Bar(
        x=daily["Day"], y=daily[column], marker_color=GREEN, marker_cornerradius=8,
        text=[f"{w}<br>{v:{fmt}}" if pd.notna(v) else "" for w, v in zip(daily["weather"], daily[column])],
        textposition="outside", hovertemplate="%{x}<br>%{y:,.0f}<extra></extra>"))
    fig.update_yaxes(title=title, range=[0, daily[column].max() * 1.3])
    return style_fig(fig, 340)


def week_heatmap(data, column, title):
    table = data.pivot_table(index="Day", columns="hour", values=column, sort=False)
    fig = go.Figure(go.Heatmap(
        z=table.values, x=[hour_label(h) for h in table.columns], y=table.index,
        colorscale=[[0, CREAM], [0.55, "#7E9A84"], [1, GREEN]], xgap=2, ygap=2,
        colorbar=dict(title=title), hovertemplate="%{y} %{x}<br>%{z:,.0f}<extra></extra>"))
    fig.update_yaxes(autorange="reversed")
    return style_fig(fig, 320)


# ----------------------------------------------------------------------------------
# Map with time-lapse over the day
# ----------------------------------------------------------------------------------
def map_section(forecast, days, key):
    st.subheader("🗺️ Bahnhofstrasse live map")
    st.caption("Press ▶ to play the day hour by hour. Circle size and colour = expected pedestrians.")
    day = st.selectbox("Day", days, format_func=day_label, key=f"map_day_{key}")
    rows = []
    for site in SITES:
        r = predict_street(day, site, forecast)
        r = r[(r["hour"] >= 7) & (r["hour"] <= 22)]
        rows.append(pd.DataFrame({"site": site, "Hour": [hour_label(h) for h in r["hour"]],
                                  "pedestrians": r["pedestrians"].to_numpy(),
                                  "lat": SITE_POS[site][0], "lon": SITE_POS[site][1]}))
    data = pd.concat(rows)
    data["Location"] = "Bahnhofstrasse " + data["site"]
    fig = px.scatter_map(
        data, lat="lat", lon="lon", size="pedestrians", color="pedestrians", animation_frame="Hour",
        hover_name="Location", hover_data={"pedestrians": ":,.0f", "lat": False, "lon": False},
        size_max=55, range_color=[0, data["pedestrians"].max()],
        color_continuous_scale=[LEVEL_COLORS["Quiet"], LEVEL_COLORS["Moderate"], LEVEL_COLORS["Busy"]],
        zoom=15.3, center={"lat": 47.3725, "lon": 8.5392}, map_style="carto-darkmatter" if DARK else "carto-positron")
    fig.add_trace(go.Scattermap(
        lat=[p[0] for p in STORE_POS.values()], lon=[p[1] for p in STORE_POS.values()],
        mode="markers+text", text=list(STORE_POS), textposition="middle left",
        marker=dict(size=11, color=GOLD), textfont=dict(color=GOLD, size=12), name="Stores",
        hoverinfo="text"))
    fig.update_layout(height=520, margin=dict(l=0, r=0, t=0, b=0), coloraxis_colorbar=dict(title="Pedestrians"),
                      paper_bgcolor="rgba(0,0,0,0)", showlegend=False, font=dict(color=TEXT))
    if fig.layout.updatemenus:
        fig.layout.updatemenus[0].buttons[0].args[1]["frame"]["duration"] = 700
    st.plotly_chart(fig, width="stretch", key=f"map_{key}")
    st.caption("Positions of the counting points and stores are approximate.")


# ----------------------------------------------------------------------------------
# Weather
# ----------------------------------------------------------------------------------
WEATHER_ICONS = {"clear": "☀️", "partly_cloudy": "⛅", "cloudy": "☁️", "fog": "🌫️",
                 "rain": "🌧️", "snow": "❄️", "wind": "💨"}
WEATHER_TEXT = {"clear": "Sunny", "partly_cloudy": "Partly cloudy", "cloudy": "Cloudy", "fog": "Fog",
                "rain": "Rain", "snow": "Snow", "wind": "Windy"}


def weather_chart(w, column, unit, color):
    """Filled curve over the day with the value written above every third hour."""
    labels = [f"{v:.0f}" if i % 3 == 0 else "" for i, v in enumerate(w[column])]
    rgb = tuple(int(color[i:i + 2], 16) for i in (1, 3, 5))
    fig = go.Figure(go.Scatter(
        x=w["Hour"], y=w[column], mode="lines+text", text=labels, textposition="top center",
        line=dict(color=color, width=3, shape="spline"), fill="tozeroy",
        fillcolor=f"rgba({rgb[0]},{rgb[1]},{rgb[2]},0.18)",
        hovertemplate=f"%{{x}}<br>%{{y:.0f}} {unit}<extra></extra>"))
    high = w[column].max()
    fig.update_yaxes(visible=False, range=[min(0, w[column].min() - 2), high + abs(high) * .25 + 1])
    return style_fig(fig, 200)


def show_weather(forecast, day):
    """Weather forecast for the selected day, in the style of a weather widget."""
    forecast = forecast.drop_duplicates("timestamp")
    w = forecast[(forecast.local.dt.date == day) & (forecast["hour"] >= 6) & (forecast["hour"] <= 23)].copy()
    h = now_hour(day)
    ref_hour = h if h is not None and 6 <= h <= 23 else 12
    ref = w[w["hour"] == ref_hour].iloc[0]
    with st.container(border=True):
        c1, c2, c3 = st.columns([1.2, 1.3, 1.5])
        c1.markdown(f"<div style='font-size:3.2rem;line-height:1.1'>{WEATHER_ICONS.get(ref['weather'], '')} "
                    f"{ref['temperature']:.0f} °C</div>", unsafe_allow_html=True)
        def reading(column, unit):
            return f"{ref[column]:.0f} {unit}" if column in ref and pd.notna(ref[column]) else "—"
        c2.markdown(f"Rain chance: {reading('rain_chance', '%')}  \nHumidity: {reading('humidity', '%')}  \n"
                    f"Wind: {reading('wind', 'km/h')}")

        c3.markdown(f"<div style='text-align:right'><span style='font-size:1.6rem;color:{GREEN}'>Weather</span>"
                    f"<br>{day.strftime('%A')}, {ref_hour:02d}:00<br>{WEATHER_TEXT.get(ref['weather'], '')}</div>",
                    unsafe_allow_html=True)
        w["Hour"] = w["hour"].map(hour_label)
        t1, t2, t3 = st.tabs(["Temperature", "Precipitation", "Wind"])
        t1.plotly_chart(weather_chart(w, "temperature", "°C", "#F2B705"), width="stretch")
        for tab, column, unit, colour, label in [
            (t2, "rain_chance", "%", "#4A7FB5", "Rain probability"),
            (t3, "wind", "km/h", "#7A8C99", "Wind speed"),
        ]:
            if column in w and w[column].notna().any():
                tab.plotly_chart(weather_chart(w, column, unit, colour), width="stretch")
            else:
                tab.caption(f"{label} is unavailable in this saved weather issue.")
    st.caption("Weather forecast: MeteoSwiss. The model uses the weather type and temperature of each hour.")


def daily_weather(forecast, days):
    """Per day: main weather of the shop hours and the max temperature, e.g. '🌧️ 12°'."""
    forecast = forecast.drop_duplicates("timestamp").assign(date=lambda f: f.local.dt.date)
    w = forecast[forecast["date"].isin(days) & (forecast["hour"] >= SHOP_HOURS[0])
                 & (forecast["hour"] < SHOP_HOURS[1])]
    return w.groupby("date").apply(
        lambda g: f"{WEATHER_ICONS.get(g['weather'].mode().iloc[0], '')} {g['temperature'].max():.0f}°",
        include_groups=False)


# ----------------------------------------------------------------------------------
# Developer mode: how good is the model on the validation period?
# ----------------------------------------------------------------------------------
@st.cache_data
def evaluation_scores():
    return pd.read_csv(DATA / "scores.csv")


METHODS = {"historical_average": "Historical average", "last_week": "Same hour last week",
           "selected_given_observed_weather": "PeakHour model"}


def model_errors():
    overall = evaluation_scores().query("scope == 'overall'").set_index("method")
    return {name: overall.at[method, "MAE"] for method, name in METHODS.items()}


def go_to(page):
    st.session_state["page"] = page


def page_home(forecast, days):
    st.markdown("""
    <div class='hero'>
      <div class='eyebrow'>Footfall forecasting · Zurich Bahnhofstrasse</div>
      <h1>Know the busiest hour<br>before it happens.</h1>
      <p>PeakHour predicts hour by hour how many people will pass Bahnhofstrasse in the next 7 days,
      using the calendar, events and the weather forecast, so stores time their marketing when it matters.</p>
    </div>""", unsafe_allow_html=True)
    errors = model_errors()
    gain = 1 - errors["PeakHour model"] / errors["Historical average"]
    st.html("<div class='kpis'>"
            + kpi(round(gain * 100), "forecast error compared with the historical average", "−", " %")
            + kpi(round(DISPLAY["median"]), "pedestrians on a typical day at our three counting points")
            + kpi(7, "hourly outlook, updated every Monday", suffix=" days")
            + "</div>" + COUNT_UP_JS, unsafe_allow_javascript=True)
    st.write("")
    st.button("🏬  I run a store: plan my next action", on_click=go_to, args=("🏬 Stores",),
              type="primary", width="stretch")
    st.write("")
    map_section(forecast, days, "home")


def page_store(forecast, days):
    st.title("🏬 For stores")
    st.caption("When is the best time for a marketing action?")
    c1, c2 = st.columns([2, 1])
    store = c1.selectbox("Store", ["Coop City", SPR, "Swatch Store"])
    period = c2.segmented_control("Period", ["Day", "Week", "Action planner"], default="Day")
    opened = retail_rows(forecast, store)
    if period == "Action planner":
        action_planner(store, opened, days)
    else:
        measure = "visitor_index" if store == SPR else "pedestrians"
        rows = add_index(opened) if store == SPR else opened
        if period == "Week":
            store_week(store, rows, days, measure, forecast)
        else:
            store_day(store, rows, days, measure, forecast)
    error_caption(STORES[store], evaluation_scores())


def measure_caption(store, measure):
    if measure == "visitor_index":
        st.caption("Index 0–100 relative to the store's own busiest hours. Store data is synthetic: "
                   "read it as an estimate, not as a visitor count.")
    else:
        st.caption(f"Expected pedestrians passing the {STORES[store]} counting point during branch opening hours.")


def store_day(store, opened, days, measure, forecast):
    day = st.selectbox("Day", days, format_func=day_label)
    rows = opened.loc[opened.local.dt.date.eq(day)]
    if rows.empty:
        st.info("The store is closed on this day.")
    elif rows[measure].isna().all():
        st.info("This day has no trained indoor profile.")
    else:
        window = best_window(rows, measure)
        h = now_hour(day)
        ref = rows[rows["hour"].eq(h) & rows[measure].notna()] if h is not None else rows.iloc[0:0]
        if ref.empty:
            ref, when = rows.loc[[rows[measure].idxmax()]], "at the peak"
        else:
            when = "right now"
        level = crowd_level(ref[measure].iloc[0], store if measure == "visitor_index" else STORES[store])
        c1, c2 = st.columns(2)
        c1.metric("Best window", f"{window[0]:02d}:00 – {window[1]:02d}:00" if window else "—")
        c2.markdown(f"<div style='padding-top:22px'>{badge(level, f'{level} {when}')}</div>",
                    unsafe_allow_html=True)
        st.plotly_chart(store_day_chart(rows, window, day, measure), width="stretch")
        measure_caption(store, measure)
        why_section(day, STORES[store], forecast, f"Footfall on Bahnhofstrasse {STORES[store]}, next to the store:")
    show_weather(forecast, day)


def store_week(store, opened, days, measure, forecast):
    weather = daily_weather(forecast, days)
    hourly, daily = [], []
    for d in days:
        rows = opened.loc[opened.local.dt.date.eq(d)].copy()
        if rows.empty or rows[measure].isna().all():
            daily.append({"Day": day_label(d), "busyness": float("nan"), "Best window": "closed" if rows.empty else "unavailable", "weather": weather.get(d, "")})
            continue
        rows["Day"] = day_label(d)
        hourly.append(rows[["Day", "hour", measure]])
        w = best_window(rows, measure)
        daily.append({"Day": day_label(d), "busyness": rows[measure].mean(),
                      "Best window": f"{w[0]:02d}:00 – {w[1]:02d}:00" if w else "—", "weather": weather.get(d, "")})
    daily = pd.DataFrame(daily)
    if not hourly:
        st.info("No eligible opening hours in this issue.")
        return
    best = daily.loc[daily["busyness"].idxmax()]
    c1, c2 = st.columns(2)
    c1.metric("Best day", best["Day"])
    c2.metric("Best window on that day", best["Best window"])
    st.subheader("Average busyness per day")
    st.plotly_chart(week_bars(daily, "busyness", "Average index while open" if measure == "visitor_index" else "Pedestrians per open hour", ".0f"), width="stretch")
    if hourly:
        st.subheader("Busyness by day and hour")
        st.plotly_chart(week_heatmap(pd.concat(hourly), measure, "Index" if measure == "visitor_index" else "Pedestrians"), width="stretch")
    st.table(daily[["Day", "Best window", "weather"]].rename(columns={"weather": "Weather"}).set_index("Day"))
    measure_caption(store, measure)


def action_planner(store, opened, days):
    st.subheader("🎯 Action planner")
    c1, c2 = st.columns(2)
    actions = list(ACTIONS) if store == SPR else ["Flyers and street promotion", "Promo stand"]
    action = c1.selectbox("What do you want to do?", actions)
    length = c2.slider("Duration (hours)", 1, 6, ACTIONS[action], key=f"duration_{action}")
    period = st.selectbox("Planning period", [None, *days], format_func=lambda d: day_label(d) if d else "Entire week")
    indoor = action in ("Tasting / sampling", "In-store event")
    if indoor:
        uplift = st.selectbox("Assumed pre-Easter uplift (%)", [0, 15, 35])
        opened = add_index(opened, uplift)
    rows = opened if period is None else opened.loc[opened.local.dt.date.eq(period)]
    measure = "visitor_index" if indoor else "pedestrians"
    measure_caption(store, measure)
    top = rank_windows(rows, measure, length, earliest=None if expired else now).head(3)
    if top.empty:
        st.info("No eligible consecutive opening hours for this activity and period.")
        return
    st.markdown("**Our top 3 slots in the next 7 days**")
    for i, (col, slot) in enumerate(zip(st.columns(3), top.itertuples()), start=1):
        if indoor:
            level = crowd_level(slot.score, store)
            detail = f"Ø index {slot.score:.2f} · {LEVEL_ICONS[level]} {level}"
        else:
            detail = f"{slot.score:,.0f} predicted street pedestrians"
        col.markdown(
            f"<div class='card'><div class='t'>#{i} · {day_label(slot.start)}</div>"
            f"<div class='b'>{slot.start:%H:%M} – {slot.end:%H:%M}</div>"
            f"<div style='color:{MUTED}'>{detail}</div></div>", unsafe_allow_html=True)
        if not expired:
            col.download_button("📅 Add to calendar", calendar_event(store, action, slot.start, slot.end),
                                file_name=f"peakhour_{slot.start:%Y%m%d_%H}.ics",
                                mime="text/calendar", key=f"ics_{i}", width="stretch")
    best = top.iloc[0]
    day = best.start.date()
    st.markdown(f"**{day_label(day)}: expected busyness and your slot**")
    st.plotly_chart(store_day_chart(rows.loc[rows.local.dt.date.eq(day)],
                                   (best.start.hour, best.end.hour or 24), day, measure), width="stretch")


def page_saved_forecast(rows):
    st.header("Saved forecast")
    street = rows[["issued_at", "lead_day", "timestamp", "local", "site", "location_id", "pedestrians"]].rename(
        columns={"local": "timestamp_local", "pedestrians": "street_prediction"})
    opened = retail_rows(rows, SPR)
    retail = pd.concat([add_index(opened, uplift).assign(assumed_uplift_pct=uplift) for uplift in (0, 15, 35)])
    retail = retail[["issued_at", "local", "assumed_uplift_pct", "visitor_index"]].rename(
        columns={"local": "timestamp_local", "visitor_index": "store_index"})
    issue = rows.issued_at

    st.caption(f"Issued {issue.iloc[0]:%d %B %Y at %H:%M} Zürich time")
    for frame in (street, retail):
        local = pd.to_datetime(frame["timestamp_local"], utc=True).dt.tz_convert("Europe/Zurich")
        frame["Zürich time"] = local.dt.strftime("%Y-%m-%d %H:%M %Z")

    st.subheader("Bahnhofstrasse pedestrian forecast")
    counts = street.pivot(index="Zürich time", columns="site", values="street_prediction")
    st.line_chart(counts, y_label="Pedestrians per hour")
    st.dataframe(counts, width="stretch")

    st.download_button("Download all street hours", street.drop(columns="Zürich time").to_csv(index=False), "street.csv", "text/csv")

    st.subheader("Sprüngli retail scenarios")
    st.caption("Each column shows the synthetic store index under an assumed Easter uplift.")
    scenarios = retail.pivot(index="Zürich time", columns="assumed_uplift_pct", values="store_index")
    scenarios.columns = [f"{pct}% uplift" for pct in scenarios.columns]
    st.dataframe(scenarios, width="stretch")
    st.download_button("Download Sprüngli scenarios", retail.drop(columns="Zürich time").to_csv(index=False),
                       "spruengli_scenarios.csv", "text/csv")


def page_developer():
    st.title("🛠️ Developer mode")
    selected = evaluation_scores().query("scope == 'overall' and method == 'selected_given_observed_weather'").iloc[0]
    st.caption(f"Feedforward neural network (MLP) · Run a366510c3fef · Test RMSE {selected.RMSE:.2f}")
    st.caption("Historical test, October 2025 to October 2026. Mean absolute error (MAE) per site "
               "for hours starting 05:00–22:00. Evaluation used observed weather.")
    mae = model_errors()

    c1, c2, c3 = st.columns(3)
    for col, (name, v) in zip([c1, c2, c3], mae.items()):
        col.metric(name, f"{v:.2f}")
    gain = 1 - mae["PeakHour model"] / mae["Historical average"]
    st.success(f"The model's error is {gain:.1%} lower than the rule of thumb managers use today.")

    st.subheader("Where the model makes the difference")
    by = pd.read_csv(DATA / "situation_mae.csv").melt(id_vars="situation", var_name="Method", value_name="MAE")

    fig = px.bar(by, x="situation", y="MAE", color="Method", barmode="group", text_auto=".0f",
                 color_discrete_sequence=["#C9BFA9", "#9AA79C", GOLD])
    fig.update_traces(marker_cornerradius=6)
    fig.update_xaxes(title=None)
    fig.update_yaxes(title="Error (pedestrians per hour)")
    st.plotly_chart(style_fig(fig, 360), width="stretch")
    st.caption("Each bar shows the mean absolute error across the scored hours in that group.")

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("What drives footfall")
        imp = pd.read_csv(DATA / "feature_importance.csv").set_index("Feature")["MAE increase"].sort_values().tail(8)

        fig = go.Figure(go.Bar(x=imp.values, y=[n.replace("is_", "").replace("_", " ") for n in imp.index],
                               orientation="h", marker_color=GREEN, marker_cornerradius=5,
                               text=[f"{v:.0f}" for v in imp.values], textposition="outside"))
        fig.update_xaxes(visible=False, range=[0, imp.max() * 1.2])
        st.plotly_chart(style_fig(fig, 340), width="stretch")
        st.caption("Increase in validation MAE after shuffling each input, in pedestrians per hour.")
    with c2:
        st.subheader("Error by location")
        by = evaluation_scores().query("scope == 'site'").copy()
        by["Method"] = by.method.map(METHODS)
        by = by.dropna(subset=["Method"])

        fig = px.bar(by, x="site", y="MAE", color="Method", barmode="group", text_auto=".0f",
                     color_discrete_sequence=["#C9BFA9", "#9AA79C", GOLD])
        fig.update_traces(marker_cornerradius=6)
        fig.update_xaxes(title=None)
        fig.update_layout(showlegend=False)
        st.plotly_chart(style_fig(fig, 340), width="stretch")

    st.subheader("Prediction vs. reality on one day")
    c1, c2 = st.columns(2)
    val = pd.read_csv(DATA / "test_days.csv.gz", parse_dates=["date"])
    d = c1.date_input("Day", value=val.date.min().date(), min_value=val.date.min().date(), max_value=val.date.max().date())
    site = c2.selectbox("Location", SITES, index=1)
    one = val.loc[val.date.dt.date.eq(d) & val.site.eq(site)].sort_values("hour").rename(columns={
        "target_count": "pedestrians_count", "selected_given_observed_weather": "model",
        "historical_average": "average"})

    if one.empty:
        st.info("No valid measurements for this day and location.")
        return
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=one["hour"], y=one["pedestrians_count"], name="Measured",
                             line=dict(color=TEXT, width=3), mode="lines+markers"))
    fig.add_trace(go.Scatter(x=one["hour"], y=one["model"], name="PeakHour model",
                             line=dict(color=GOLD, width=3, shape="spline")))
    fig.add_trace(go.Scatter(x=one["hour"], y=one["average"], name="Historical average",
                             line=dict(color="#9AA79C", width=2, dash="dot")))
    fig.update_xaxes(title="Hour", dtick=1)
    fig.update_yaxes(title="Pedestrians")
    st.plotly_chart(style_fig(fig, 360), width="stretch")

    with st.expander("Test results and prediction check"):
        scores = evaluation_scores()
        scope = st.selectbox("Test results", ["overall", "site", "lead_day"])
        st.dataframe(scores.loc[scores.scope.eq(scope)].dropna(axis=1, how="all"), hide_index=True)
        record = pd.read_csv(DATA / "replay.csv", parse_dates=["timestamp"])
        record["app_prediction"] = predict(load_model(), add_calendar(record))
        st.dataframe(record, hide_index=True)
        st.caption("Earlier candidate scores from this period had been inspected. Actual future-weather accuracy, "
                   "shop entries and campaign effects have not been established.")


# ----------------------------------------------------------------------------------
def footer():
    photo = f" · {PHOTO_CREDIT}" if HERO_PHOTO.exists() else ""
    st.markdown(f"""
<div class='footer'>
  {logo(26, "flex-start")}
  <div class='cols'>
    <div><b>About</b><br>Hourly footfall forecasts for Zurich's Bahnhofstrasse, so stores time their
      marketing.<br>Fabrizio Steiner &amp; Ruben Hidalgo · Introduction to ML &amp; DL ·
      University of St. Gallen (HSG), 2026</div>
    <div><b>Data sources</b><br>Pedestrian counts: City of Zurich, hystreet
      (<a href="https://data.stadt-zuerich.ch" target="_blank">data.stadt-zuerich.ch</a>)<br>
      Weather: <a href="https://www.meteoswiss.admin.ch" target="_blank">MeteoSwiss</a><br>
      Map: © OpenStreetMap contributors, © CARTO{photo}</div>
    <div><b>Please note</b><br>PeakHour shows forecasts, not guarantees. Store figures are synthetic estimates
      (index 0–100), not real visitor counts. The app stores no personal data.</div>
  </div>
</div>""", unsafe_allow_html=True)


st.set_page_config(page_title="PeakHour · Bahnhofstrasse footfall forecast", page_icon=favicon(),
                   layout="wide", initial_sidebar_state="collapsed")
st.markdown(css(), unsafe_allow_html=True)

PAGES = ["🏠 Home", "🏬 Stores", "Saved forecast", "🛠️ Developer"]
st.session_state.setdefault("page", PAGES[0])
nav, mode, brand = st.columns([5, 1.2, 1.8], vertical_alignment="center")
with nav:
    page = st.segmented_control("Navigation", PAGES, key="page", label_visibility="collapsed")
mode.toggle("🌙 Dark", key="dark")
brand.markdown(logo(), unsafe_allow_html=True)
page = page or PAGES[0]

if page == "🛠️ Developer":
    page_developer()
else:
    now = pd.Timestamp.now(tz=ZONE)
    issue, forecast = choose_issue(now)
    forecast["weather"] = forecast.weather_condition.str.replace("-", "_")
    days = sorted(forecast.local.dt.date.unique())
    expired = now >= forecast.local.max() + pd.Timedelta(hours=1)
    if expired:
        st.warning("This forecast has expired. The planner shows historical slots.")
    elif issue < str(due_issue(now)):
        st.warning("A newer forecast is due. Showing the last available or selected earlier issue.")
    if page == "Saved forecast":
        page_saved_forecast(forecast)
    else:
        {"🏠 Home": page_home, "🏬 Stores": page_store}[page](forecast, days)
footer()

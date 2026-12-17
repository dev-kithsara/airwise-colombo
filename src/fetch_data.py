"""
src/fetch_data.py
Fetch historical and live Air Quality + Weather data for Colombo from Open-Meteo APIs.
Attribution: Data provided by Open-Meteo (CC BY 4.0) & Copernicus Atmosphere Monitoring Service (CAMS).
"""

from datetime import date, timedelta
from pathlib import Path
import time
import requests
import pandas as pd

# Colombo Coordinates
COLOMBO_LAT = 6.9271
COLOMBO_LON = 79.8612
TIMEZONE = "Asia/Colombo"

# Open-Meteo Endpoints
AQ_API_URL = "https://air-quality-api.open-meteo.com/v1/air-quality"
WEATHER_ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
WEATHER_FORECAST_URL = "https://api.open-meteo.com/v1/forecast"

AQ_HOURLY_VARS = [
    "pm2_5",
    "pm10",
    "nitrogen_dioxide",
    "sulphur_dioxide",
    "ozone",
    "carbon_monoxide",
    "dust",
    "aerosol_optical_depth",
]

WEATHER_HOURLY_VARS = [
    "temperature_2m",
    "relative_humidity_2m",
    "precipitation",
    "wind_speed_10m",
    "wind_direction_10m",
    "surface_pressure",
    "cloud_cover",
    "boundary_layer_height",
]

RAW_DATA_DIR = Path("data/raw")


def _request_with_retry(url: str, params: dict, retries: int = 3, backoff: float = 2.0) -> dict:
    """Perform GET request with simple exponential backoff."""
    for attempt in range(1, retries + 1):
        try:
            resp = requests.get(url, params=params, timeout=60)
            resp.raise_for_status()
            data = resp.json()
            if data.get("error"):
                raise ValueError(f"Open-Meteo API Error: {data.get('reason', 'Unknown error')}")
            return data
        except Exception as exc:
            if attempt == retries:
                raise RuntimeError(f"Failed after {retries} attempts for {url}: {exc}") from exc
            wait_s = backoff * attempt
            print(f"  [Retry {attempt}/{retries}] Error: {exc}. Waiting {wait_s:.1f}s...")
            time.sleep(wait_s)
    return {}


def _hourly_json_to_df(data: dict) -> pd.DataFrame:
    """Convert Open-Meteo hourly JSON response to a clean DataFrame."""
    hourly = data.get("hourly", {})
    df = pd.DataFrame(hourly)
    df["time"] = pd.to_datetime(df["time"])
    return df


def _year_chunks(start_date: date, end_date: date):
    """Yield (chunk_start, chunk_end) tuples year by year to prevent API timeouts."""
    curr = start_date
    while curr <= end_date:
        year_end = date(curr.year, 12, 31)
        chunk_end = min(year_end, end_date)
        yield curr, chunk_end
        curr = chunk_end + timedelta(days=1)


def fetch_historical_range(
    url: str,
    hourly_vars: list[str],
    start_date: date,
    end_date: date,
    label: str,
) -> pd.DataFrame:
    """Fetch multi-year hourly data in yearly chunks."""
    frames = []
    for chunk_start, chunk_end in _year_chunks(start_date, end_date):
        print(f"Fetching {label}: {chunk_start} -> {chunk_end} ...")
        params = {
            "latitude": COLOMBO_LAT,
            "longitude": COLOMBO_LON,
            "start_date": chunk_start.isoformat(),
            "end_date": chunk_end.isoformat(),
            "hourly": ",".join(hourly_vars),
            "timezone": TIMEZONE,
        }
        payload = _request_with_retry(url, params)
        frames.append(_hourly_json_to_df(payload))
        time.sleep(0.5)  # Polite rate-limit pause

    combined = pd.concat(frames, ignore_index=True)
    combined = combined.drop_duplicates(subset=["time"]).sort_values("time").reset_index(drop=True)
    return combined


def fetch_and_save_historical(
    start_date_str: str = "2022-08-01",
    end_date_str: str | None = None,
) -> pd.DataFrame:
    """Download historical AQ & Weather data for Colombo, merge, and save to data/raw/."""
    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)

    start_d = date.fromisoformat(start_date_str)
    # Default end_date = 7 days ago to avoid ERA5 historical archive lag
    end_d = date.fromisoformat(end_date_str) if end_date_str else (date.today() - timedelta(days=7))

    print(f"=== AirWise Colombo Historical Fetch ({start_d} to {end_d}) ===")
    aq_df = fetch_historical_range(AQ_API_URL, AQ_HOURLY_VARS, start_d, end_d, label="Air Quality")
    weather_df = fetch_historical_range(
        WEATHER_ARCHIVE_URL, WEATHER_HOURLY_VARS, start_d, end_d, label="Weather"
    )

    merged_df = pd.merge(aq_df, weather_df, on="time", how="inner")

    # Save individual & merged datasets (CSV for easy inspection, Parquet for fast ML loading)
    aq_df.to_csv(RAW_DATA_DIR / "colombo_aq_hourly.csv", index=False)
    weather_df.to_csv(RAW_DATA_DIR / "colombo_weather_hourly.csv", index=False)
    merged_df.to_csv(RAW_DATA_DIR / "colombo_hourly_merged.csv", index=False)
    merged_df.to_parquet(RAW_DATA_DIR / "colombo_hourly_merged.parquet", index=False)

    print("\n✅ Saved files to data/raw/:")
    print(f"   - Total merged hourly rows: {len(merged_df):,}")
    print(f"   - Date range: {merged_df['time'].min()} to {merged_df['time'].max()}")
    print("\nMissing value percentage per column:")
    missing_pct = (merged_df.isna().mean() * 100).round(2)
    print(missing_pct.to_string())

    return merged_df


def fetch_live_data(past_days: int = 14, forecast_days: int = 4) -> pd.DataFrame:
    """
    Fetch recent past + next 72h+ live Air Quality & Weather forecast for Streamlit inference.
    Note: boundary_layer_height is requested from forecast API where supported.
    """
    aq_params = {
        "latitude": COLOMBO_LAT,
        "longitude": COLOMBO_LON,
        "hourly": ",".join(AQ_HOURLY_VARS),
        "past_days": past_days,
        "forecast_days": forecast_days,
        "timezone": TIMEZONE,
    }
    weather_params = {
        "latitude": COLOMBO_LAT,
        "longitude": COLOMBO_LON,
        "hourly": ",".join(WEATHER_HOURLY_VARS),
        "past_days": past_days,
        "forecast_days": forecast_days,
        "timezone": TIMEZONE,
    }

    aq_df = _hourly_json_to_df(_request_with_retry(AQ_API_URL, aq_params))
    weather_df = _hourly_json_to_df(_request_with_retry(WEATHER_FORECAST_URL, weather_params))
    return pd.merge(aq_df, weather_df, on="time", how="inner")


if __name__ == "__main__":
    fetch_and_save_historical()
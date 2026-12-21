"""Weather forecast download and processing for sunset prediction.

This module handles downloading archived HRRR and GFS forecast data using herbie-data,
extracting the needed variables along the sunset rays, and caching the results.

Key design principles:
- Download only the variables needed (byte-range subsetting via herbie)
- Extract ray features immediately, delete raw GRIB files
- Cache extracted features as Parquet for fast reuse
- Support both historical (archive) and live (live) modes

EXPERIMENTAL: not validated against an independent read of the GRIB data;
nearest-neighbour sampling can snap to grid edges for long rays.
"""

from __future__ import annotations

import logging
import os
import shutil
import time
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import xarray as xr
from herbie import Herbie

from sunset.rays import (
    RaySamplingConfig,
    compute_ray_sample_points_for_window,
    extract_ray_features_from_forecast,
    get_forecast_valid_time,
    DEFAULT_CLOUD_LAYERS,
)
from sunset.windows import SunsetWindow

logger = logging.getLogger(__name__)

# Variable mapping: our names -> GRIB variable names
# HRRR and GFS use slightly different naming conventions
HRRR_VARIABLES = {
    "TCDC": "TCDC:entire atmosphere",
    "LCDC": "LCDC:low cloud layer",
    "MCDC": "MCDC:middle cloud layer",
    "HCDC": "HCDC:high cloud layer",
    "RH": "RH:2 m above ground",
    "TMP": "TMP:2 m above ground",
    "PRATE": "PRATE:surface",
    "VIS": "VIS:surface",
    "PWAT": "PWAT:entire atmosphere",
}

GFS_VARIABLES = {
    "TCDC": "TCDC:entire atmosphere",
    "LCDC": "LCDC:low cloud layer",
    "MCDC": "MCDC:middle cloud layer",
    "HCDC": "HCDC:high cloud layer",
    "RH": "RH:2 m above ground",
    "TMP": "TMP:2 m above ground",
    "PRATE": "PRATE:surface",
    "VIS": "VIS:surface",
    "PWAT": "PWAT:entire atmosphere",
}


@dataclass
class ForecastConfig:
    """Configuration for forecast download."""
    # Model selection
    model: str  # "hrrr" or "gfs"

    # Lead time in hours
    lead_hours: int

    # Variables to download (subset of HRRR_VARIABLES/GFS_VARIABLES keys)
    variables: list[str] = None

    # Output directory for raw GRIB files (temporary)
    grib_dir: Path = Path("data/grib_cache")

    # Output directory for extracted features
    features_dir: Path = Path("data/features/weather")

    # Whether to keep raw GRIB files after extraction
    keep_gribs: bool = False

    # Download timeout
    timeout: int = 120

    # Ray sampling config
    ray_config: Optional[RaySamplingConfig] = None

    def __post_init__(self):
        if self.variables is None:
            self.variables = list(DEFAULT_CLOUD_LAYERS)
        if self.ray_config is None:
            self.ray_config = RaySamplingConfig()

        self.grib_dir = Path(self.grib_dir)
        self.features_dir = Path(self.features_dir)
        self.grib_dir.mkdir(parents=True, exist_ok=True)
        self.features_dir.mkdir(parents=True, exist_ok=True)


def get_variable_name(model: str, var_key: str) -> str:
    """Get the full GRIB variable name for a model and variable key."""
    if model.lower() == "hrrr":
        return HRRR_VARIABLES.get(var_key, var_key)
    elif model.lower() == "gfs":
        return GFS_VARIABLES.get(var_key, var_key)
    else:
        return var_key


def download_forecast_variables(
    valid_time: datetime,
    config: ForecastConfig,
    site_id: str = "unknown",
) -> dict[str, xr.DataArray]:
    """Download forecast variables for a specific valid time.

    Args:
        valid_time: Forecast valid time (UTC)
        config: ForecastConfig with model, lead_hours, variables
        site_id: Site identifier for logging

    Returns:
        Dict mapping variable keys to xarray DataArrays
    """
    model = config.model.lower()
    lead = config.lead_hours
    var_keys = config.variables

    # Compute model run time from valid time and lead
    # Herbie expects the model run date as timezone-naive UTC
    model_run_time = valid_time - timedelta(hours=lead)
    # Ensure timezone-naive UTC for Herbie
    if model_run_time.tzinfo is not None:
        model_run_time = model_run_time.replace(tzinfo=None)

    logger.info(f"Downloading {model.upper()} forecast for {site_id}: "
                f"model_run={model_run_time}, valid={valid_time}, lead={lead}h, vars={var_keys}")

    # Create Herbie object with model run date (naive UTC)
    try:
        H = Herbie(
            model_run_time,
            model=model,
            fxx=lead,
            save_dir=config.grib_dir,
            verbose=False,
        )
    except Exception as e:
        logger.error(f"Failed to create Herbie object: {e}")
        raise

    # Download each variable
    forecast_data = {}
    for var_key in var_keys:
        grib_var = get_variable_name(model, var_key)
        try:
            start = time.time()
            local_path = H.download(grib_var, save_dir=config.grib_dir, overwrite=False, verbose=False)
            elapsed = time.time() - start

            # Open with xarray
            if model == "gfs":
                # GFS needs stepType filter for some variables
                ds = xr.open_dataset(local_path, engine="cfgrib",
                                     filter_by_keys={"stepType": "instant"})
            else:
                ds = xr.open_dataset(local_path, engine="cfgrib")

            # Find the data variable (usually first non-coordinate variable)
            data_vars = [v for v in ds.data_vars if v not in ds.coords]
            if not data_vars:
                logger.warning(f"No data variables found in {local_path}")
                ds.close()
                continue

            var_name = data_vars[0]
            da = ds[var_name].squeeze()  # Remove singleton dimensions
            forecast_data[var_key] = da

            file_size = Path(local_path).stat().st_size
            logger.debug(f"  {var_key} ({grib_var}): {file_size/1024:.1f} KB, "
                        f"{elapsed:.1f}s, shape={da.shape}, dims={da.dims}")

            ds.close()

        except Exception as e:
            logger.warning(f"  {var_key} ({grib_var}): FAILED - {e}")

    return forecast_data


def extract_features_for_site_date(
    site_id: str,
    lat: float,
    lon: float,
    window: SunsetWindow,
    config: ForecastConfig,
) -> Optional[pd.DataFrame]:
    """Extract ray features for a single site and date from forecast data.

    Args:
        site_id: Site identifier
        lat: Site latitude
        lon: Site longitude
        window: SunsetWindow with sunset time and azimuth
        config: ForecastConfig

    Returns:
        DataFrame with one row of features, or None if failed
    """
    # Get forecast valid time
    valid_time = get_forecast_valid_time(window.sunset_time, config.lead_hours)

    # Download forecast variables
    try:
        forecast_data = download_forecast_variables(valid_time, config, site_id)
    except Exception as e:
        logger.error(f"Forecast download failed for {site_id} on {window.date}: {e}")
        return None

    if not forecast_data:
        logger.warning(f"No forecast data retrieved for {site_id} on {window.date}")
        return None

    # Extract ray features
    try:
        ray_features = extract_ray_features_from_forecast(
            site_id=site_id,
            lat=lat,
            lon=lon,
            sunset_azimuth=window.sunset_azimuth,
            forecast_data=forecast_data,
            valid_time=valid_time,
            lead_hours=config.lead_hours,
            config=config.ray_config,
        )
    except Exception as e:
        logger.error(f"Ray feature extraction failed for {site_id} on {window.date}: {e}")
        return None

    # Convert to DataFrame row
    row = ray_features.to_dict()
    df = pd.DataFrame([row])
    return df


def get_features_path(config: ForecastConfig, site_id: str, date: datetime) -> Path:
    """Get the Parquet file path for cached features."""
    date_str = date.strftime("%Y-%m-%d")
    model_dir = config.features_dir / config.model.lower() / f"lead{config.lead_hours}h"
    model_dir.mkdir(parents=True, exist_ok=True)
    return model_dir / f"{site_id}_{date_str}.parquet"


def extract_and_cache_features(
    site_id: str,
    lat: float,
    lon: float,
    window: SunsetWindow,
    config: ForecastConfig,
    overwrite: bool = False,
) -> Optional[pd.DataFrame]:
    """Extract features and cache to Parquet.

    Args:
        site_id: Site identifier
        lat: Site latitude
        lon: Site longitude
        window: SunsetWindow
        config: ForecastConfig
        overwrite: If True, re-extract even if cached

    Returns:
        DataFrame with features, or None if failed
    """
    cache_path = get_features_path(config, site_id, window.date)

    # Check cache
    if cache_path.exists() and not overwrite:
        logger.info(f"Loading cached features: {cache_path}")
        try:
            return pd.read_parquet(cache_path)
        except Exception as e:
            logger.warning(f"Failed to load cache {cache_path}: {e}")

    # Extract features
    df = extract_features_for_site_date(site_id, lat, lon, window, config)
    if df is None:
        return None

    # Save to cache
    try:
        df.to_parquet(cache_path, index=False)
        logger.info(f"Cached features to {cache_path}")
    except Exception as e:
        logger.warning(f"Failed to cache features: {e}")

    return df


def batch_extract_features(
    sites: list[dict],  # Each dict has site_id, lat, lon
    windows: list[SunsetWindow],
    config: ForecastConfig,
    overwrite: bool = False,
    max_workers: int = 1,
) -> pd.DataFrame:
    """Extract features for multiple sites and dates.

    Args:
        sites: List of site dicts with site_id, lat, lon
        windows: List of SunsetWindow objects
        config: ForecastConfig
        overwrite: If True, re-extract cached features
        max_workers: Number of parallel workers (1 = sequential)

    Returns:
        Combined DataFrame with all features
    """
    from concurrent.futures import ThreadPoolExecutor, as_completed

    # Build site lookup
    site_lookup = {s["site_id"]: s for s in sites}

    # Match windows to sites
    tasks = []
    for window in windows:
        if window.site_id in site_lookup:
            site = site_lookup[window.site_id]
            tasks.append((site["site_id"], site["lat"], site["lon"], window))

    logger.info(f"Extracting features for {len(tasks)} site-date combinations")

    results = []
    failed = 0

    if max_workers > 1:
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {
                executor.submit(
                    extract_and_cache_features,
                    site_id, lat, lon, window, config, overwrite
                ): (site_id, window.date)
                for site_id, lat, lon, window in tasks
            }

            for future in as_completed(futures):
                site_id, date = futures[future]
                try:
                    df = future.result()
                    if df is not None:
                        results.append(df)
                    else:
                        failed += 1
                except Exception as e:
                    logger.error(f"Task failed for {site_id} on {date}: {e}")
                    failed += 1
    else:
        for site_id, lat, lon, window in tasks:
            df = extract_and_cache_features(site_id, lat, lon, window, config, overwrite)
            if df is not None:
                results.append(df)
            else:
                failed += 1

    if results:
        combined = pd.concat(results, ignore_index=True)
        logger.info(f"Successfully extracted features for {len(results)} site-dates, {failed} failed")
        return combined
    else:
        logger.warning("No features extracted successfully")
        return pd.DataFrame()


def load_cached_features(
    config: ForecastConfig,
    site_ids: Optional[list[str]] = None,
    start_date: Optional[datetime] = None,
    end_date: Optional[datetime] = None,
) -> pd.DataFrame:
    """Load cached features from Parquet files.

    Args:
        config: ForecastConfig (determines model/lead directory)
        site_ids: Optional list of site IDs to filter
        start_date: Optional start date filter
        end_date: Optional end date filter

    Returns:
        Combined DataFrame
    """
    model_dir = config.features_dir / config.model.lower() / f"lead{config.lead_hours}h"
    if not model_dir.exists():
        return pd.DataFrame()

    all_dfs = []
    for parquet_file in model_dir.glob("*.parquet"):
        # Parse site_id and date from filename
        # Format: {site_id}_{YYYY-MM-DD}.parquet
        try:
            parts = parquet_file.stem.split("_")
            if len(parts) < 2:
                continue
            site_id = parts[0]
            date_str = "_".join(parts[1:])
            file_date = datetime.strptime(date_str, "%Y-%m-%d")

            if site_ids and site_id not in site_ids:
                continue
            if start_date and file_date < start_date:
                continue
            if end_date and file_date > end_date:
                continue

            df = pd.read_parquet(parquet_file)
            all_dfs.append(df)
        except Exception as e:
            logger.warning(f"Failed to load {parquet_file}: {e}")

    if all_dfs:
        return pd.concat(all_dfs, ignore_index=True)
    return pd.DataFrame()


def cleanup_grib_cache(config: ForecastConfig, older_than_days: int = 7) -> int:
    """Clean up old GRIB files to save disk space.

    Args:
        config: ForecastConfig (for grib_dir)
        older_than_days: Delete files older than this many days

    Returns:
        Number of files deleted
    """
    cutoff = time.time() - (older_than_days * 86400)
    deleted = 0

    for grib_file in config.grib_dir.rglob("*.grib2"):
        try:
            if grib_file.stat().st_mtime < cutoff:
                grib_file.unlink()
                deleted += 1
        except Exception:
            pass

    # Also clean up empty directories
    for dirpath in config.grib_dir.rglob("*"):
        if dirpath.is_dir() and not any(dirpath.iterdir()):
            try:
                dirpath.rmdir()
            except Exception:
                pass

    if deleted > 0:
        logger.info(f"Cleaned up {deleted} old GRIB files")

    return deleted


if __name__ == "__main__":
    import logging
    logging.basicConfig(level=logging.INFO)

    # Test configuration
    config = ForecastConfig(
        model="hrrr",
        lead_hours=10,
        variables=["TCDC", "LCDC", "MCDC", "HCDC"],
    )

    # Test variable name mapping
    print("Variable mappings:")
    for k, v in HRRR_VARIABLES.items():
        print(f"  {k} -> {v}")

    # Test forecast valid time
    from zoneinfo import ZoneInfo
    sunset = datetime(2024, 6, 21, 20, 30, tzinfo=ZoneInfo("America/Denver"))
    valid = get_forecast_valid_time(sunset, 10)
    print(f"\nSunset: {sunset}")
    print(f"HRRR valid time (10h lead): {valid}")

    valid_gfs = get_forecast_valid_time(sunset, 36)
    print(f"GFS valid time (36h lead): {valid_gfs}")
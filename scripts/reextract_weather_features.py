#!/usr/bin/env python
"""Re-extract weather features with the fixed interpolation code."""

import logging
import pandas as pd
from pathlib import Path
from datetime import datetime

from src.sunset.sites import get_provisional_sites
from src.sunset.windows import calculate_sunset_windows_for_period
from src.sunset.weather import ForecastConfig, batch_extract_features

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# Get sites
sites = get_provisional_sites()
print(f"Sites: {[s.site_id for s in sites]}")

site_dicts = [{'site_id': s.site_id, 'lat': s.latitude, 'lon': s.longitude} for s in sites]

# Use historical dates where archive data is available
start_date = datetime(2024, 6, 15)
end_date = datetime(2024, 6, 21)

all_windows = []
for site in sites:
    windows = calculate_sunset_windows_for_period(
        site.site_id, site.latitude, site.longitude,
        start_date, end_date, site.timezone
    )
    all_windows.extend(windows)

print(f'Processing {len(all_windows)} windows for {len(sites)} sites')

# HRRR 10h lead
hrrr_config = ForecastConfig(model='hrrr', lead_hours=10)
hrrr_features = batch_extract_features(site_dicts, all_windows, hrrr_config, overwrite=True)
print(f'HRRR 10h: extracted {len(hrrr_features)} feature rows')

# Check for NaN values
if len(hrrr_features) > 0:
    ray_cols = [c for c in hrrr_features.columns if c.startswith('ray') and '_layer' in c]
    nan_count = hrrr_features[ray_cols].isna().sum().sum()
    total_count = len(ray_cols) * len(hrrr_features)
    print(f'  NaN count in ray columns: {nan_count}/{total_count}')

    # Show sample values
    if len(hrrr_features) > 0:
        print(f'  Sample ray values (first row):')
        for col in ray_cols[:5]:
            print(f'    {col}: {hrrr_features[col].iloc[0]}')

# GFS 36h lead
gfs_config = ForecastConfig(model='gfs', lead_hours=36)
gfs_features = batch_extract_features(site_dicts, all_windows, gfs_config, overwrite=True)
print(f'GFS 36h: extracted {len(gfs_features)} feature rows')

if len(gfs_features) > 0:
    ray_cols = [c for c in gfs_features.columns if c.startswith('ray') and '_layer' in c]
    nan_count = gfs_features[ray_cols].isna().sum().sum()
    total_count = len(ray_cols) * len(gfs_features)
    print(f'  NaN count in ray columns: {nan_count}/{total_count}')

print('\nDone!')
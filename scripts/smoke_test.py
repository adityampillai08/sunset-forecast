#!/usr/bin/env python
"""Smoke test the pipeline on harvardhemlock2."""

import urllib.request
import io
import re
import time
from datetime import datetime, timedelta
import os

# Simple sunset calculation using pvlib directly
import numpy as np
import pandas as pd
from pvlib import solarposition

# Site: harvardhemlock2 (UTC-5, SW-facing, lat 42.539407, lon -72.177976)
site = 'harvardhemlock2'
lat = 42.539407
lon = -72.177976
utc_offset = -5

def calculate_sunset_simple(date, lat, lon):
    """Calculate sunset time using pvlib. Returns UTC time."""
    # Create time range in UTC (pvlib uses UTC internally)
    times_utc = pd.date_range(
        start=datetime(date.year, date.month, date.day, 21, 0),  # UTC
        end=datetime(date.year, date.month, date.day, 4, 0),    # UTC next day
        freq='1min'
    )

    # Calculate solar position
    solpos = solarposition.get_solarposition(times_utc, lat, lon)
    elevations = solpos['apparent_elevation'].values

    # Find sunset: elevation crosses zero going down
    for i in range(len(elevations) - 1):
        if elevations[i] > 0 and elevations[i + 1] <= 0:
            return times_utc[i].to_pydatetime()  # Return UTC time

    raise ValueError(f'Could not calculate sunset for {date}')

# Date range: 2024-06-15 to 2024-06-21 (7 evenings)
start_date = datetime(2024, 6, 15)
end_date = datetime(2024, 6, 21)

print('=== Step C: Sunset window selection ===')
print(f'Site: {site}')
print(f'UTC Offset: {utc_offset} (local standard time)')
print(f'Date range: {start_date.date()} to {end_date.date()}')
print()

# Get sunset times for each day
sunset_days = []
current = start_date
while current <= end_date:
    sunset_utc = calculate_sunset_simple(current.date(), lat, lon)
    # UTC-5 means local = UTC - 5
    # But utc_offset = -5, so local = UTC + utc_offset = UTC - 5
    sunset_local = sunset_utc + timedelta(hours=utc_offset)

    sunset_days.append({
        'date': current.date(),
        'sunset_utc': sunset_utc,
        'sunset_local': sunset_local,
    })
    current += timedelta(days=1)

print('Sunset times (local standard time, UTC-5):')
for d in sunset_days:
    print(f"  {d['date']}: {d['sunset_local'].strftime('%H:%M:%S')} local ({d['sunset_utc'].strftime('%H:%M:%S')} UTC)")

# For each day, get the list of images and find sunset-window ones
print()
print('Finding sunset-window images and downloading...')

downloaded_count = 0
valid_count = 0
failed_count = 0
sample_saved = []

for day_info in sunset_days:
    date = day_info['date']
    date_str = date.strftime('%Y-%m-%d')

    # Get browse page for the day to list images
    browse_url = f'https://phenocam.nau.edu/webcam/browse/{site}/{date.year}/{date.month:02d}/{date.day:02d}/'

    req = urllib.request.Request(browse_url, headers={'User-Agent': 'Mozilla/5.0'})
    resp = urllib.request.urlopen(req, timeout=30)
    html = resp.read().decode('utf-8')

    # Extract all image filenames
    img_pattern = r'/data/thumbnails/([^/"]+)/(20\d{2})/(\d{2})/([^/"]+_(\d{4})_(\d{2})_(\d{2})_(\d{6})\.jpg)'
    matches = re.findall(img_pattern, html)

    sunset_local = day_info['sunset_local']
    sunset_min = sunset_local - timedelta(minutes=20)
    sunset_max = sunset_local + timedelta(minutes=40)

    print(f'\n{date_str} sunset {sunset_local.strftime("%H:%M:%S")} local [{sunset_min.strftime("%H:%M")}-{sunset_max.strftime("%H:%M")}]')

    window_files = []
    for m in matches:
        full_path, year, month, filename, year2, month2, day2, time_str = m
        hour = int(time_str[:2])
        minute = int(time_str[2:4])
        second = int(time_str[4:6])

        file_time = datetime.strptime(f'{hour:02d}:{minute:02d}:{second:02d}', '%H:%M:%S').replace(
            year=int(year), month=int(month), day=date.day
        )

        # Compare times
        file_td = timedelta(hours=hour, minutes=minute, seconds=second)
        window_start = timedelta(hours=sunset_min.hour, minutes=sunset_min.minute, seconds=sunset_min.second)
        window_end = timedelta(hours=sunset_max.hour, minutes=sunset_max.minute, seconds=sunset_max.second)

        if window_start <= file_td <= window_end:
            window_files.append({
                'filename': filename,
                'time': file_time,
            })

    if window_files:
        for f in window_files:
            # Download from archive path
            archive_url = f'https://phenocam.nau.edu/data/archive/{site}/{date.year}/{date.month:02d}/{f["filename"]}'

            req = urllib.request.Request(archive_url, headers={'User-Agent': 'Mozilla/5.0'})
            try:
                resp = urllib.request.urlopen(req, timeout=30)
                content = resp.read()

                # Verify it's a valid image
                img_data = io.BytesIO(content)
                from PIL import Image
                img = Image.open(img_data)
                img.verify()

                # Save
                os.makedirs('data/raw/phenocam_images/harvardhemlock2/2024/06', exist_ok=True)
                filepath = f'data/raw/phenocam_images/{site}/2024/06/{f["filename"]}'
                with open(filepath, 'wb') as out:
                    out.write(content)

                print(f'  {f["time"].strftime("%H:%M:%S")} - {f["filename"]} ({len(content)} bytes)')
                downloaded_count += 1
                if valid_count < 3:  # Save only 3 samples
                    valid_count += 1
                    sample_saved.append(filepath)

            except Exception as e:
                print(f'  {f["time"].strftime("%H:%M:%S")} - FAILED: {e}')
                failed_count += 1
    else:
        print('  No files in window')

print(f'\n=== Summary ===')
print(f'Files in sunset window: {downloaded_count}')
print(f'Valid downloads: {downloaded_count}')
print(f'Failed: {failed_count}')
print(f'Sample files saved: {sample_saved}')
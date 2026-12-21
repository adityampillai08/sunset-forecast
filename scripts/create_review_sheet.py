#!/usr/bin/env python
"""
Create review sheet with specific labeled images from harvardhemlock2 2024-06-15.
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from datetime import datetime, timedelta
import pandas as pd

# Site coordinates
LAT = 42.539407
LON = -72.177976

print("Creating review sheet...")

# Calculate sunset time for June 15, 2024
from pvlib import solarposition

# Find sunset
test_date = datetime(2024, 6, 16, 0, 0)  # June 16 UTC start
times_utc = pd.date_range(test_date - timedelta(hours=6), test_date + timedelta(hours=3), freq='1min')
solpos = solarposition.get_solarposition(times_utc, LAT, LON)
elevations = solpos['apparent_elevation'].values

sunset_utc = None
for i in range(len(elevations) - 1):
    if elevations[i] > 0 and elevations[i + 1] <= 0:
        sunset_utc = times_utc[i].to_pydatetime()
        break

sunset_local = sunset_utc - timedelta(hours=5)
print(f"June 15 sunset: {sunset_local.strftime('%H:%M:%S')} local")

# Window: 20 min before to 40 min after sunset
window_start = sunset_local - timedelta(minutes=20)
window_end = sunset_local + timedelta(minutes=40)

print(f"Window: {window_start.strftime('%H:%M:%S')} to {window_end.strftime('%H:%M:%S')}")

# Select images:
# 1. First image after 05:00
# 2. Sunset - 20 min
# 3. Sunset
# 4. Sunset + 40 min
# 5. Last image of the day

raw_dir = Path('data/raw/phenocam_images/harvardhemlock2/2024/06')
all_files = sorted([f.name for f in raw_dir.glob('*.jpg')])

# Filter for June 15
june15_files = [f for f in all_files if '2024_06_15' in f]
june15_files.sort()

print(f"\nJune 15 files on disk: {len(june15_files)}")
for f in june15_files:
    print(f"  {f}")

# Select specific files
selected = {}

# 1. First image after 05:00
for f in june15_files:
    import re
    match = re.search(r'_(\d{6})\.jpg$', f)
    if match:
        time_str = match.group(1)
        hour = int(time_str[:2])
        minute = int(time_str[2:4])
        if hour >= 5:
            # Check if it's around sunrise (early morning)
            local_time = datetime(2024, 6, 15, hour, minute)
            # Get solar elevation
            utc_time = local_time + timedelta(hours=5)
            solpos_morn = solarposition.get_solarposition([pd.Timestamp(utc_time)], LAT, LON)
            elev = solpos_morn['apparent_elevation'].iloc[0]
            if elev < 0:  # Still night
                continue
            selected['first_after_5am'] = f
            break

# 2. Sunset - 20 min (window start)
target_time = window_start - timedelta(minutes=0)  # The 19:06 file
for f in june15_files:
    match = re.search(r'_(\d{6})\.jpg$', f)
    if match:
        time_str = match.group(1)
        hour = int(time_str[:2])
        minute = int(time_str[2:4])
        local_time = datetime(2024, 6, 15, hour, minute)
        if local_time == window_start:
            selected['sunset_minus_20'] = f
            break

# 3. Sunset
for f in june15_files:
    match = re.search(r'_(\d{6})\.jpg$', f)
    if match:
        time_str = match.group(1)
        hour = int(time_str[:2])
        minute = int(time_str[2:4])
        second = int(time_str[4:6])
        local_time = datetime(2024, 6, 15, hour, minute, second)
        if abs((local_time - sunset_local).total_seconds()) <= 60:
            selected['sunset'] = f
            break

# 4. Sunset + 40 min
for f in june15_files:
    match = re.search(r'_(\d{6})\.jpg$', f)
    if match:
        time_str = match.group(1)
        hour = int(time_str[:2])
        minute = int(time_str[2:4])
        local_time = datetime(2024, 6, 15, hour, minute)
        if local_time == window_end:
            selected['sunset_plus_40'] = f
            break

# 5. Last image of the day
selected['last_of_day'] = june15_files[-1]

print(f"\nSelected images: {selected}")

# Create image grid
images = []
for key in ['first_after_5am', 'sunset_minus_20', 'sunset', 'sunset_plus_40', 'last_of_day']:
    if key in selected:
        filepath = raw_dir / selected[key]
        if filepath.exists():
            img = cv2.imread(str(filepath))
            if img is not None:
                images.append(img)

# Create grid
if len(images) >= 1:
    thumb_size = (320, 240)
    resized = [cv2.resize(img, thumb_size) for img in images]

    # Create grid (5 images in a row or column)
    max_width = max(img.shape[1] for img in resized)
    total_height = sum(img.shape[0] for img in resized) + (len(resized) - 1) * 10
    total_width = max_width + 20

    sheet = np.ones((total_height, total_width, 3), dtype=np.uint8) * 240

    y_pos = 0
    for i, img in enumerate(resized):
        h, w = img.shape[:2]
        sheet[y_pos:y_pos+h, 5:5+w] = img
        y_pos += h + 10

    output_path = 'data/scratch/review_sheet.png'
    cv2.imwrite(output_path, sheet)
    print(f"\nReview sheet saved to {output_path}")
    print(f"Dimensions: {total_width}x{total_height}")

    # Also add labels
    plt.figure(figsize=(10, 6))
    for i, (key, filename) in enumerate(selected.items()):
        filepath = raw_dir / filename
        if filepath.exists():
            img = cv2.imread(str(filepath))
            if img is not None:
                plt.subplot(1, 5, i+1)
                plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))

                # Add labels
                match = re.search(r'_(\d{6})\.jpg$', filename)
                if match:
                    time_str = match.group(1)
                    hour = int(time_str[:2])
                    minute = int(time_str[2:4])
                    second = int(time_str[4:6])
                    local_time = datetime(2024, 6, 15, hour, minute, second)
                    minutes_rel = (local_time - sunset_local).total_seconds() / 60

                    plt.title(f'{filename}\n{hour:02d}:{minute:02d} ({minutes_rel:+.0f} min)', fontsize=8)
                plt.axis('off')

    plt.tight_layout()
    plt.savefig('data/scratch/review_sheet.png', dpi=100, bbox_inches='tight')
    print(f"Review sheet with labels saved to data/scratch/review_sheet.png")
#!/usr/bin/env python
"""
Enhanced Image Rating Tool for Sunset Quality Assessment - Phase 4.

This script provides an interactive interface for rating sunset images on a 1-5 scale.
Images are displayed with their timestamp, computed sunset time, and sky mask overlay.

Phase 4 enhancements:
- Structured output with image_id linking to manifest
- Sky mask overlay toggle (m key)
- Previous/next navigation (p/n keys)
- Progress persistence (resume interrupted sessions)
- Integration with pixel/CLIP features for comparison display

Usage:
    python scripts/rate_images.py --manifest data/interim/image_manifest.parquet --output data/labels/initial_50_ratings.csv --max-images 60
    python scripts/rate_images.py --images-dir data/raw/images --output data/labels/ratings.csv --max-images 50
"""

import argparse
import csv
import json
from datetime import datetime
from pathlib import Path
from typing import Optional, List, Dict, Any

import cv2
import numpy as np
from PIL import Image
import pandas as pd


def parse_image_timestamp(filename: str) -> Optional[datetime]:
    """Parse timestamp from PhenoCam-style filename.

    Expected formats:
    - YYYY-MM-DD_HH-MM_SS.jpg
    - YYYYMMDD_HHMMSS.jpg
    - YYYY-MM-DD/HH-MM-SS_*.jpg
    """
    import re

    # Try to find YYYY-MM-DD_HH-MM-SS pattern
    patterns = [
        r'(\d{4})-(\d{2})-(\d{2})[_\-](\d{2})-(\d{2})-(\d{2})',
        r'(\d{4})(\d{2})(\d{2})[_\-](\d{2})(\d{2})(\d{2})',
    ]

    for pattern in patterns:
        match = re.search(pattern, filename)
        if match:
            groups = match.groups()
            try:
                if len(groups) == 6:
                    return datetime(
                        int(groups[0]), int(groups[1]), int(groups[2]),
                        int(groups[3]), int(groups[4]), int(groups[5])
                    )
            except (ValueError, IndexError):
                continue
    return None


def compute_solar_position(lat: float, lon: float, time: datetime, tz: str = "America/New_York") -> tuple:
    """Compute solar position for a given location and time.

    Returns (elevation, azimuth) in degrees.
    """
    try:
        from zoneinfo import ZoneInfo
        from sunset.sun import calculate_solar_elevation, calculate_solar_azimuth

        tz_aware_time = time.replace(tzinfo=ZoneInfo(tz))

        elevation = calculate_solar_elevation(lat, lon, tz_aware_time)
        azimuth = calculate_solar_azimuth(lat, lon, tz_aware_time)
        return elevation, azimuth
    except Exception as e:
        print(f"  Warning: Solar position calculation failed: {e}")
        return None, None


def load_sky_mask(site_id: str, mask_dir: Path = Path("data/masks")) -> Optional[np.ndarray]:
    """Load sky mask for a site."""
    try:
        from sunset.masks import load_mask
        mask_obj = load_mask(site_id, mask_dir)
        if mask_obj:
            return mask_obj.load_mask()
    except Exception as e:
        print(f"  Warning: Could not load sky mask for {site_id}: {e}")
    return None


def apply_mask_overlay(img: np.ndarray, mask: np.ndarray, alpha: float = 0.3, color: tuple = (0, 255, 0)) -> np.ndarray:
    """Apply semi-transparent mask overlay to image."""
    if mask.shape != img.shape[:2]:
        mask = cv2.resize(mask.astype(np.uint8), (img.shape[1], img.shape[0]),
                          interpolation=cv2.INTER_NEAREST).astype(bool)

    overlay = img.copy()
    overlay[mask] = cv2.addWeighted(overlay[mask], 1 - alpha, np.full_like(overlay[mask], color), alpha, 0)
    return overlay


def load_existing_ratings(output_csv: Path) -> Dict[str, Dict]:
    """Load existing ratings from CSV for resume capability."""
    if not output_csv.exists():
        return {}

    try:
        df = pd.read_csv(output_csv)
        ratings = {}
        for _, row in df.iterrows():
            ratings[row['image_path']] = row.to_dict()
        print(f"Loaded {len(ratings)} existing ratings from {output_csv}")
        return ratings
    except Exception as e:
        print(f"  Warning: Could not load existing ratings: {e}")
        return {}


def find_images_from_directory(images_dir: Path, max_images: int = 50) -> List[Dict[str, Any]]:
    """Find all images in the directory structure.

    Returns list of dicts with path, filename, and timestamp info.
    """
    images = []
    extensions = {'.jpg', '.jpeg', '.png', '.tif', '.tiff'}

    for ext in extensions:
        for img_path in images_dir.rglob(f'*{ext}'):
            timestamp = parse_image_timestamp(img_path.name)
            if timestamp:
                images.append({
                    'path': img_path,
                    'filename': img_path.name,
                    'timestamp': timestamp,
                    'site': img_path.parent.name,
                    'source': 'directory'
                })
            if len(images) >= max_images:
                break
        if len(images) >= max_images:
            break

    return sorted(images, key=lambda x: x['timestamp'])


def find_images_from_manifest(manifest_path: Path, max_images: int = 50) -> List[Dict[str, Any]]:
    """Find images from the image manifest.

    Selects a diverse sample across sites and dates.
    """
    if not manifest_path.exists():
        print(f"Manifest not found: {manifest_path}")
        return []

    df = pd.read_parquet(manifest_path)

    # Filter for valid, downloaded images
    valid = df[
        (df['download_status'] == 'downloaded') &
        (df['validation_status'] == 'valid')
    ].copy()

    if len(valid) == 0:
        print("No valid downloaded images in manifest")
        return []

    # Convert timestamps
    from dateutil.parser import isoparse
    valid['original_timestamp'] = valid['original_timestamp'].apply(isoparse)
    valid['site_id'] = valid['site_id'].astype(str)

    # Sort by site and date for diversity
    valid = valid.sort_values(['site_id', 'original_timestamp'])

    # Select diverse sample: max per site
    max_per_site = max(1, max_images // 4)
    selected = []
    site_counts = {}

    for _, row in valid.iterrows():
        site = row['site_id']
        count = site_counts.get(site, 0)
        if count < max_per_site:
            selected.append({
                'path': Path(row['local_path']),
                'filename': row['original_filename'],
                'timestamp': row['original_timestamp'],
                'site': site,
                'source': 'manifest',
                'image_id': row['image_id'],
                'sunset_time': isoparse(row['sunset_time']),
                'sunset_azimuth': row['sunset_azimuth'],
            })
            site_counts[site] = count + 1
        if len(selected) >= max_images:
            break

    return selected


def display_image_with_opencv(img_path: Path) -> np.ndarray:
    """Load and display image using OpenCV."""
    img = cv2.imread(str(img_path))
    if img is None:
        # Try PIL as fallback
        try:
            pil_img = Image.open(img_path)
            img = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
        except Exception:
            return None
    return img


def create_rating_window(
    img: np.ndarray,
    title: str,
    pixel_score: Optional[float] = None,
    clip_score: Optional[float] = None,
    show_mask: bool = False,
    mask: Optional[np.ndarray] = None,
) -> tuple:
    """Create an enhanced window with rating controls and feature display.

    Display image with overlay showing:
    - Title and rating instructions
    - Pixel score and CLIP score (if available)
    - Sky mask overlay (toggle with 'm')

    Returns (rating, action) where action is one of:
    - 'rate': rating 1-5
    - 'skip': q key
    - 'next': n key
    - 'prev': p key
    - 'toggle_mask': m key
    - 'quit': Esc key
    """
    cv2.namedWindow(title, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(title, 900, 650)

    h, w = img.shape[:2]

    # Keep original for mask toggling
    original_img = img.copy()

    # State
    current_show_mask = show_mask
    display_img = apply_mask_overlay(original_img, mask) if current_show_mask and mask is not None else original_img

    def draw_overlay(display_img, pixel_score, clip_score, show_mask):
        """Draw info overlay on image."""
        overlay = display_img.copy()
        h, w = overlay.shape[:2]

        # Draw semi-transparent rectangle at top for info
        cv2.rectangle(overlay, (0, 0), (w, 100), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.7, display_img, 0.3, 0, display_img)

        # Title
        cv2.putText(display_img, title, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        # Rating instructions
        cv2.putText(display_img, "Rate: 1=Poor  2=Bad  3=Avg  4=Good  5=Excellent",
                    (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)

        # Feature scores
        info_parts = []
        if pixel_score is not None:
            info_parts.append(f"Pixel: {pixel_score:.2f}")
        if clip_score is not None:
            info_parts.append(f"CLIP: {clip_score:.2f}")
        if show_mask:
            info_parts.append("[MASK ON]")
        info_str = "  |  ".join(info_parts)
        if info_str:
            cv2.putText(display_img, info_str, (10, 85), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 255, 200), 1)

        # Bottom controls
        cv2.putText(display_img, "Keys: 1-5=Rate | q=Skip | m=Mask | p=Prev | n=Next | Esc=Done",
                    (10, h - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 180, 180), 1)

        return display_img

    # Initial draw
    display_img = draw_overlay(display_img, pixel_score, clip_score, current_show_mask)
    cv2.imshow(title, display_img)

    rating = 0
    action = 'skip'

    while True:
        key = cv2.waitKey(0) & 0xFF
        if key == ord('1'):
            rating = 1
            action = 'rate'
            break
        elif key == ord('2'):
            rating = 2
            action = 'rate'
            break
        elif key == ord('3'):
            rating = 3
            action = 'rate'
            break
        elif key == ord('4'):
            rating = 4
            action = 'rate'
            break
        elif key == ord('5'):
            rating = 5
            action = 'rate'
            break
        elif key == ord('q'):
            rating = 0
            action = 'skip'
            break
        elif key == ord('m') and mask is not None:
            current_show_mask = not current_show_mask
            display_img = apply_mask_overlay(original_img, mask) if current_show_mask else original_img.copy()
            display_img = draw_overlay(display_img, pixel_score, clip_score, current_show_mask)
            cv2.imshow(title, display_img)
        elif key == ord('n'):
            rating = 0
            action = 'next'
            break
        elif key == ord('p'):
            rating = 0
            action = 'prev'
            break
        elif key == 27:  # Esc
            rating = 0
            action = 'quit'
            break

    cv2.destroyWindow(title)
    return rating, action, current_show_mask


def create_enhanced_gui(
    images: List[Dict[str, Any]],
    output_csv: Path,
    mask_dir: Path = Path("data/masks"),
    pixel_features_path: Optional[Path] = None,
    clip_features_path: Optional[Path] = None,
) -> List[Dict]:
    """Enhanced interactive image rating GUI with feature display and navigation.

    Features:
    - Sky mask overlay toggle (m key)
    - Previous/next navigation (p/n keys)
    - Progress persistence (auto-save every 5 ratings)
    - Pixel score and CLIP score display
    - Resume from existing ratings CSV
    """
    # Load feature data if provided
    pixel_features = None
    clip_features = None
    if pixel_features_path and pixel_features_path.exists():
        pixel_features = pd.read_parquet(pixel_features_path)
        print(f"Loaded pixel features for {len(pixel_features)} images")
    if clip_features_path and clip_features_path.exists():
        clip_features = pd.read_parquet(clip_features_path)
        print(f"Loaded CLIP features for {len(clip_features)} images")

    # Load existing ratings for resume
    existing_ratings = load_existing_ratings(output_csv)
    rated_paths = set(existing_ratings.keys())

    ratings = []
    i = 0
    show_mask = False
    current_mask = None

    print(f"\n=== Enhanced Image Rating Tool (Phase 4) ===")
    print(f"Found {len(images)} images to rate")
    print(f"Already rated: {len(rated_paths)}")
    print(f"Press 1-5 to rate, q to skip, m to toggle mask, p=prev, n=next, Esc to finish and save\n")

    while i < len(images):
        img_info = images[i]
        img_path = img_info['path']
        img_path_str = str(img_path)
        timestamp = img_info['timestamp']
        site = img_info['site']

        # Skip already rated
        if img_path_str in rated_paths:
            print(f"[{i+1}/{len(images)}] {img_path.name} - already rated ({existing_ratings[img_path_str]['rating']}), skipping")
            ratings.append(existing_ratings[img_path_str])
            i += 1
            continue

        print(f"[{i+1}/{len(images)}] {img_path.name} @ {timestamp} (site: {site})")

        # Compute solar position
        lat = 40.0
        lon = -105.0
        elev, az = compute_solar_position(lat, lon, timestamp)
        if elev is not None:
            print(f"  Solar elevation: {elev:.1f}°, azimuth: {az:.1f}°")
        if 'sunset_time' in img_info and 'sunset_azimuth' in img_info:
            print(f"  Sunset time: {img_info['sunset_time']}, azimuth: {img_info['sunset_azimuth']:.1f}°")

        # Load image
        img = display_image_with_opencv(img_path)
        if img is None:
            print(f"  Warning: Could not load image")
            i += 1
            continue

        # Load mask
        if current_mask is None or current_mask.shape[:2] != img.shape[:2]:
            current_mask = load_sky_mask(site, mask_dir)

        # Get feature scores
        pixel_score = None
        clip_score = None
        image_id = img_info.get('image_id', '')
        if pixel_features is not None and 'image_id' in pixel_features.columns:
            match = pixel_features[pixel_features['image_id'] == image_id]
            if len(match) > 0 and 'pixel_score' in match.columns:
                pixel_score = match.iloc[0]['pixel_score']
        if clip_features is not None and 'image_id' in clip_features.columns:
            match = clip_features[clip_features['image_id'] == image_id]
            if len(match) > 0:
                # Compute CLIP score from embedding if available
                clip_score = 0.5  # Placeholder - would compute similarity to prototypes

        title = f"[{i+1}/{len(images)}] {img_path.name} | {timestamp} | Elev: {elev:.1f}°" if elev else f"[{i+1}/{len(images)}] {img_path.name}"

        rating, action, show_mask = create_rating_window(
            img, title, pixel_score, clip_score, show_mask, current_mask
        )

        if action == 'rate':
            rating_entry = {
                'site': site,
                'date': timestamp.date(),
                'timestamp': timestamp.isoformat(),
                'filename': img_path.name,
                'image_path': img_path_str,
                'rating': rating,
                'solar_elevation': round(elev, 2) if elev else None,
                'solar_azimuth': round(az, 2) if az else None,
                'pixel_score': pixel_score,
                'clip_score': clip_score,
            }
            # Add manifest metadata if available
            if 'image_id' in img_info:
                rating_entry['image_id'] = img_info['image_id']
            if 'sunset_time' in img_info:
                rating_entry['sunset_time'] = img_info['sunset_time'].isoformat()
            if 'sunset_azimuth' in img_info:
                rating_entry['sunset_azimuth'] = img_info['sunset_azimuth']

            ratings.append(rating_entry)
            print(f"  Rating: {rating} | Pixel: {pixel_score:.2f}" if pixel_score else f"  Rating: {rating}")

            # Auto-save every 5 ratings
            if len([r for r in ratings if 'image_path' in r]) % 5 == 0:
                save_ratings(ratings, output_csv)
                print(f"  [Auto-saved]")

            i += 1

        elif action == 'skip':
            print(f"  Skipped")
            i += 1

        elif action == 'next':
            print(f"  Next")
            i += 1

        elif action == 'prev':
            if i > 0:
                i -= 1
                print(f"  Previous")
            else:
                print(f"  Already at first image")

        elif action == 'quit':
            print(f"  Quitting...")
            break

    # Final save
    save_ratings(ratings, output_csv)
    return ratings


def save_ratings(ratings: List[Dict], output_csv: Path) -> None:
    """Save ratings to CSV file."""
    if not ratings:
        print("No ratings to save")
        return

    output_csv.parent.mkdir(parents=True, exist_ok=True)

    with open(output_csv, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=ratings[0].keys())
        writer.writeheader()
        writer.writerows(ratings)

    print(f"Saved {len(ratings)} ratings to {output_csv}")


def main():
    parser = argparse.ArgumentParser(description='Rate sunset images for quality')
    parser.add_argument('--images-dir', type=Path, default=None,
                        help='Directory containing images (alternative to --manifest)')
    parser.add_argument('--manifest', type=Path, default=None,
                        help='Image manifest parquet file (alternative to --images-dir)')
    parser.add_argument('--output', type=Path, default=Path('data/labels/initial_50_ratings.csv'),
                        help='Output CSV file for ratings')
    parser.add_argument('--lat', type=float, default=40.0, help='Default latitude for solar calculations')
    parser.add_argument('--lon', type=float, default=-105.0, help='Default longitude for solar calculations')
    parser.add_argument('--max-images', type=int, default=50, help='Maximum images to rate')
    parser.add_argument('--pixel-features', type=Path, default=None,
                        help='Path to pixel features parquet for score display')
    parser.add_argument('--clip-features', type=Path, default=None,
                        help='Path to CLIP features parquet for score display')
    parser.add_argument('--enhanced', action='store_true',
                        help='Use enhanced GUI with mask toggle, navigation, and feature scores')

    args = parser.parse_args()

    if not args.images_dir and not args.manifest:
        print("Error: Must specify either --images-dir or --manifest")
        return

    if args.images_dir and not args.images_dir.exists():
        print(f"Error: Images directory not found: {args.images_dir}")
        return

    if args.manifest and not args.manifest.exists():
        print(f"Error: Manifest not found: {args.manifest}")
        return

    # Find images
    if args.manifest:
        images = find_images_from_manifest(args.manifest, args.max_images)
    else:
        images = find_images_from_directory(args.images_dir, args.max_images)

    if not images:
        print("No images found to rate")
        return

    # Create interactive GUI
    if args.enhanced:
        ratings = create_enhanced_gui(
            images, args.output,
            pixel_features_path=args.pixel_features,
            clip_features_path=args.clip_features,
        )
    else:
        # Use simple GUI for backward compatibility
        ratings = create_simple_gui(images, args.output)

    # Save results
    save_ratings(ratings, args.output)


def create_simple_gui(images: List[Dict[str, Any]], output_csv: Path) -> List[Dict]:
    """Interactive image rating GUI using OpenCV (legacy simple version).

    For each image, display it with timestamp info and wait for user input.
    """
    ratings = []

    print(f"\n=== Image Rating Tool ===")
    print(f"Found {len(images)} images to rate")
    print(f"Press 1-5 to rate, q to skip, Esc to finish\n")

    for i, img_info in enumerate(images):
        img_path = img_info['path']
        timestamp = img_info['timestamp']
        site = img_info['site']

        print(f"[{i+1}/{len(images)}] {img_path.name} @ {timestamp} (site: {site})")

        # Compute solar position - use site-specific lat/lon if available
        # For now use a default - in practice we'd look up site coordinates
        lat = 40.0
        lon = -105.0

        # Try to get site coordinates from manifest if available
        if 'sunset_time' in img_info and 'sunset_azimuth' in img_info:
            elev, az = compute_solar_position(lat, lon, timestamp)
            if elev is not None:
                print(f"  Solar elevation: {elev:.1f}°, azimuth: {az:.1f}°")
                print(f"  Sunset time: {img_info['sunset_time']}, azimuth: {img_info['sunset_azimuth']:.1f}°")
        else:
            elev, az = compute_solar_position(lat, lon, timestamp)
            if elev is not None:
                print(f"  Solar elevation: {elev:.1f}°, azimuth: {az:.1f}°")

        # Load and display image
        img = display_image_with_opencv(img_path)
        if img is None:
            print(f"  Warning: Could not load image")
            continue

        title = f"[{i+1}/{len(images)}] {img_path.name} | {timestamp} | Elev: {elev:.1f}°" if elev else f"[{i+1}/{len(images)}] {img_path.name}"
        rating = create_rating_window(img, title)

        if rating == 0:
            print(f"  Skipped")
            continue

        rating_entry = {
            'site': site,
            'date': timestamp.date(),
            'timestamp': timestamp.isoformat(),
            'filename': img_path.name,
            'image_path': str(img_path),
            'rating': rating,
            'solar_elevation': round(elev, 2) if elev else None,
            'solar_azimuth': round(az, 2) if az else None
        }
        # Add manifest metadata if available
        if 'image_id' in img_info:
            rating_entry['image_id'] = img_info['image_id']
        if 'sunset_time' in img_info:
            rating_entry['sunset_time'] = img_info['sunset_time'].isoformat()
        if 'sunset_azimuth' in img_info:
            rating_entry['sunset_azimuth'] = img_info['sunset_azimuth']

        ratings.append(rating_entry)
        print(f"  Rating: {rating}\n")

    return ratings


if __name__ == '__main__':
    main()
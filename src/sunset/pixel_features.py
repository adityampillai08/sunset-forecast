"""Pixel-based sunset quality features extracted from sky-masked images.

This module computes measurable visual features from sky pixels only,
using the existing sky masks. Features are designed to capture
sunset-relevant color and spatial patterns without requiring human labels.
"""

from __future__ import annotations

import logging
import hashlib
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import pandas as pd
from PIL import Image

from sunset.masks import load_mask, get_sky_pixels, SkyMask

logger = logging.getLogger(__name__)


@dataclass
class PixelFeatureRecord:
    """Container for pixel-based features of a single image."""
    image_id: str
    site_id: str
    original_timestamp: datetime
    original_filename: str
    local_path: str

    # Basic sky statistics
    sky_pixel_count: int = 0
    sky_fraction: float = 0.0

    # RGB statistics
    rgb_mean_r: float = 0.0
    rgb_mean_g: float = 0.0
    rgb_mean_b: float = 0.0
    rgb_std_r: float = 0.0
    rgb_std_g: float = 0.0
    rgb_std_b: float = 0.0
    rgb_min_r: float = 0.0
    rgb_min_g: float = 0.0
    rgb_min_b: float = 0.0
    rgb_max_r: float = 0.0
    rgb_max_g: float = 0.0
    rgb_max_b: float = 0.0

    # HSV statistics
    hsv_mean_h: float = 0.0
    hsv_mean_s: float = 0.0
    hsv_mean_v: float = 0.0
    hsv_std_h: float = 0.0
    hsv_std_s: float = 0.0
    hsv_std_v: float = 0.0

    # Warm color proportions (in HSV space)
    # Orange/red: hue ~ 0-30 or 150-180 (OpenCV: 0-15 or 75-90)
    warm_pixel_proportion: float = 0.0      # hue in [0, 15] U [75, 90], saturation > 0.3
    orange_pixel_proportion: float = 0.0    # hue in [5, 15], saturation > 0.3
    red_pixel_proportion: float = 0.0       # hue in [0, 5] U [75, 90], saturation > 0.3
    yellow_pixel_proportion: float = 0.0    # hue in [15, 35], saturation > 0.3

    # Saturation statistics (on warm pixels only)
    warm_saturation_mean: float = 0.0
    warm_saturation_std: float = 0.0
    warm_saturation_max: float = 0.0

    # Brightness/value statistics
    sky_brightness_mean: float = 0.0
    sky_brightness_std: float = 0.0
    sky_brightness_min: float = 0.0
    sky_brightness_max: float = 0.0

    # Clipped/overexposed pixels (V > 0.95 or RGB > 250)
    clipped_pixel_proportion: float = 0.0

    # Color variation / diversity
    hue_entropy: float = 0.0
    saturation_entropy: float = 0.0

    # Spatial gradients (vertical and horizontal)
    vertical_hue_gradient: float = 0.0
    vertical_saturation_gradient: float = 0.0
    vertical_brightness_gradient: float = 0.0
    horizontal_hue_gradient: float = 0.0
    horizontal_saturation_gradient: float = 0.0
    horizontal_brightness_gradient: float = 0.0

    # Warm color spatial distribution
    warm_upper_fraction: float = 0.0    # proportion of warm pixels in upper half
    warm_lower_fraction: float = 0.0    # proportion of warm pixels in lower half
    warm_left_fraction: float = 0.0
    warm_right_fraction: float = 0.0

    # Horizon band features (bottom 20% of sky)
    horizon_brightness_mean: float = 0.0
    horizon_saturation_mean: float = 0.0
    horizon_warm_proportion: float = 0.0
    horizon_contrast: float = 0.0       # std of brightness in horizon band

    # Upper sky features (top 50% of sky)
    upper_brightness_mean: float = 0.0
    upper_warm_proportion: float = 0.0

    # Quality flags
    mask_missing: bool = False
    image_corrupted: bool = False
    insufficient_sky_pixels: bool = False
    sha256: str = ""

    def to_dict(self) -> dict:
        return {k: v for k, v in self.__dict__.items()}

    @classmethod
    def from_dict(cls, d: dict) -> "PixelFeatureRecord":
        return cls(**d)


# HSV thresholds (OpenCV uses H: 0-179, S: 0-255, V: 0-255)
HUE_RED_1_MAX = 15      # 0-15 degrees
HUE_RED_2_MIN = 75      # 150-180 degrees -> 75-90 in OpenCV
HUE_RED_2_MAX = 90
HUE_ORANGE_MIN = 5
HUE_ORANGE_MAX = 15
HUE_YELLOW_MIN = 15
HUE_YELLOW_MAX = 35
SATURATION_THRESHOLD = 76   # ~0.3 * 255
VALUE_CLIP_THRESHOLD = 242  # ~0.95 * 255


def compute_sha256(image_path: Path) -> str:
    """Compute SHA256 hash of image file."""
    sha256_hash = hashlib.sha256()
    with open(image_path, 'rb') as f:
        for chunk in iter(lambda: f.read(8192), b''):
            sha256_hash.update(chunk)
    return sha256_hash.hexdigest()


def load_image_rgb(image_path: Path) -> Optional[np.ndarray]:
    """Load image as RGB array."""
    try:
        img = cv2.imread(str(image_path))
        if img is None:
            # Try PIL as fallback
            with Image.open(image_path) as pil_img:
                img = cv2.cvtColor(np.array(pil_img.convert('RGB')), cv2.COLOR_RGB2BGR)
        if img is None:
            return None
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    except Exception as e:
        logger.warning(f"Failed to load image {image_path}: {e}")
        return None


def rgb_to_hsv_vectorized(rgb: np.ndarray) -> np.ndarray:
    """Convert RGB array to HSV using OpenCV (vectorized)."""
    # rgb shape: (N, 3) or (H, W, 3)
    # OpenCV expects BGR
    if rgb.ndim == 2:
        bgr = rgb[:, [2, 1, 0]].astype(np.uint8).reshape(1, -1, 3)
    else:
        bgr = rgb[:, :, [2, 1, 0]].astype(np.uint8)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    if hsv.ndim == 3 and hsv.shape[0] == 1:
        hsv = hsv.reshape(-1, 3)
    return hsv.astype(np.float32)


def extract_pixel_features(
    image_path: Path,
    site_id: str,
    image_id: str,
    original_timestamp: datetime,
    original_filename: str,
    mask: Optional[SkyMask] = None,
) -> PixelFeatureRecord:
    """Extract pixel-based sunset features from a single image.

    Args:
        image_path: Path to image file
        site_id: Site identifier
        image_id: Unique image identifier
        original_timestamp: Image timestamp (timezone-aware)
        original_filename: Original filename
        mask: SkyMask object (loaded if not provided)

    Returns:
        PixelFeatureRecord with all computed features
    """
    record = PixelFeatureRecord(
        image_id=image_id,
        site_id=site_id,
        original_timestamp=original_timestamp,
        original_filename=original_filename,
        local_path=str(image_path),
    )

    # Compute SHA256
    try:
        record.sha256 = compute_sha256(image_path)
    except Exception as e:
        logger.warning(f"SHA256 computation failed for {image_path}: {e}")

    # Load image
    rgb = load_image_rgb(image_path)
    if rgb is None:
        record.image_corrupted = True
        return record

    h, w = rgb.shape[:2]

    # Load or use provided mask
    if mask is None:
        mask = load_mask(site_id)
        if mask is None:
            record.mask_missing = True
            # Use full image as fallback (not ideal but allows processing)
            sky_mask = np.ones((h, w), dtype=bool)
        else:
            sky_mask = mask.load_mask()
            # Resize mask if needed
            if sky_mask.shape != (h, w):
                sky_mask = cv2.resize(
                    sky_mask.astype(np.uint8), (w, h),
                    interpolation=cv2.INTER_NEAREST
                ).astype(bool)
    else:
        sky_mask = mask.load_mask()
        if sky_mask.shape != (h, w):
            sky_mask = cv2.resize(
                sky_mask.astype(np.uint8), (w, h),
                interpolation=cv2.INTER_NEAREST
            ).astype(bool)

    record.sky_pixel_count = int(np.sum(sky_mask))
    record.sky_fraction = record.sky_pixel_count / (h * w)

    if record.sky_pixel_count < 100:
        record.insufficient_sky_pixels = True
        logger.warning(f"Insufficient sky pixels ({record.sky_pixel_count}) for {image_id}")
        return record

    # Extract sky pixels
    sky_rgb = rgb[sky_mask]  # Shape: (N, 3)
    sky_hsv = rgb_to_hsv_vectorized(sky_rgb)  # Shape: (N, 3)

    h_vals = sky_hsv[:, 0]
    s_vals = sky_hsv[:, 1]
    v_vals = sky_hsv[:, 2]

    # RGB statistics
    record.rgb_mean_r = float(np.mean(sky_rgb[:, 0]))
    record.rgb_mean_g = float(np.mean(sky_rgb[:, 1]))
    record.rgb_mean_b = float(np.mean(sky_rgb[:, 2]))
    record.rgb_std_r = float(np.std(sky_rgb[:, 0]))
    record.rgb_std_g = float(np.std(sky_rgb[:, 1]))
    record.rgb_std_b = float(np.std(sky_rgb[:, 2]))
    record.rgb_min_r = float(np.min(sky_rgb[:, 0]))
    record.rgb_min_g = float(np.min(sky_rgb[:, 1]))
    record.rgb_min_b = float(np.min(sky_rgb[:, 2]))
    record.rgb_max_r = float(np.max(sky_rgb[:, 0]))
    record.rgb_max_g = float(np.max(sky_rgb[:, 1]))
    record.rgb_max_b = float(np.max(sky_rgb[:, 2]))

    # HSV statistics
    record.hsv_mean_h = float(np.mean(h_vals))
    record.hsv_mean_s = float(np.mean(s_vals))
    record.hsv_mean_v = float(np.mean(v_vals))
    record.hsv_std_h = float(np.std(h_vals))
    record.hsv_std_s = float(np.std(s_vals))
    record.hsv_std_v = float(np.std(v_vals))

    # Brightness statistics
    record.sky_brightness_mean = record.hsv_mean_v
    record.sky_brightness_std = record.hsv_std_v
    record.sky_brightness_min = float(np.min(v_vals))
    record.sky_brightness_max = float(np.max(v_vals))

    # Clipped pixels (overexposed)
    clipped = np.sum((sky_rgb > VALUE_CLIP_THRESHOLD).any(axis=1)) / len(sky_rgb)
    record.clipped_pixel_proportion = float(clipped)

    # Warm color masks
    # Red: hue in [0, 15] U [75, 90]
    red_mask = ((h_vals <= HUE_RED_1_MAX) | ((h_vals >= HUE_RED_2_MIN) & (h_vals <= HUE_RED_2_MAX))) & (s_vals > SATURATION_THRESHOLD)
    # Orange: hue in [5, 15]
    orange_mask = (h_vals >= HUE_ORANGE_MIN) & (h_vals <= HUE_ORANGE_MAX) & (s_vals > SATURATION_THRESHOLD)
    # Yellow: hue in [15, 35]
    yellow_mask = (h_vals >= HUE_YELLOW_MIN) & (h_vals <= HUE_YELLOW_MAX) & (s_vals > SATURATION_THRESHOLD)
    # Combined warm
    warm_mask = red_mask | orange_mask | yellow_mask

    record.warm_pixel_proportion = float(np.mean(warm_mask))
    record.orange_pixel_proportion = float(np.mean(orange_mask))
    record.red_pixel_proportion = float(np.mean(red_mask))
    record.yellow_pixel_proportion = float(np.mean(yellow_mask))

    # Warm saturation statistics
    warm_s = s_vals[warm_mask]
    if len(warm_s) > 0:
        record.warm_saturation_mean = float(np.mean(warm_s))
        record.warm_saturation_std = float(np.std(warm_s))
        record.warm_saturation_max = float(np.max(warm_s))

    # Entropy (color diversity)
    def entropy(values, bins=32):
        hist, _ = np.histogram(values, bins=bins, range=(0, 255 if values.max() > 180 else 180))
        hist = hist / hist.sum()
        hist = hist[hist > 0]
        return float(-np.sum(hist * np.log2(hist)))

    record.hue_entropy = entropy(h_vals, bins=36)
    record.saturation_entropy = entropy(s_vals, bins=32)

    # Spatial gradients - need to map sky pixels back to image coordinates
    # Get coordinates of sky pixels
    sky_coords = np.argwhere(sky_mask)  # (N, 2) with (y, x)
    if len(sky_coords) > 10:
        # Create full HSV image for gradient computation
        full_hsv = cv2.cvtColor(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), cv2.COLOR_BGR2HSV).astype(np.float32)

        # Vertical gradient (along y axis) - sample at sky pixel locations
        y_coords = sky_coords[:, 0]
        x_coords = sky_coords[:, 1]

        # Compute gradients using Sobel on full image, then sample at sky locations
        h_channel = full_hsv[:, :, 0]
        s_channel = full_hsv[:, :, 1]
        v_channel = full_hsv[:, :, 2]

        grad_h_y = cv2.Sobel(h_channel, cv2.CV_32F, 0, 1, ksize=3)
        grad_s_y = cv2.Sobel(s_channel, cv2.CV_32F, 0, 1, ksize=3)
        grad_v_y = cv2.Sobel(v_channel, cv2.CV_32F, 0, 1, ksize=3)
        grad_h_x = cv2.Sobel(h_channel, cv2.CV_32F, 1, 0, ksize=3)
        grad_s_x = cv2.Sobel(s_channel, cv2.CV_32F, 1, 0, ksize=3)
        grad_v_x = cv2.Sobel(v_channel, cv2.CV_32F, 1, 0, ksize=3)

        record.vertical_hue_gradient = float(np.mean(np.abs(grad_h_y[y_coords, x_coords])))
        record.vertical_saturation_gradient = float(np.mean(np.abs(grad_s_y[y_coords, x_coords])))
        record.vertical_brightness_gradient = float(np.mean(np.abs(grad_v_y[y_coords, x_coords])))
        record.horizontal_hue_gradient = float(np.mean(np.abs(grad_h_x[y_coords, x_coords])))
        record.horizontal_saturation_gradient = float(np.mean(np.abs(grad_s_x[y_coords, x_coords])))
        record.horizontal_brightness_gradient = float(np.mean(np.abs(grad_v_x[y_coords, x_coords])))

    # Spatial distribution of warm colors
    if np.any(warm_mask):
        warm_y = y_coords[warm_mask]
        warm_x = x_coords[warm_mask]
        h_mid = h / 2
        w_mid = w / 2

        record.warm_upper_fraction = float(np.mean(warm_y < h_mid))
        record.warm_lower_fraction = float(np.mean(warm_y >= h_mid))
        record.warm_left_fraction = float(np.mean(warm_x < w_mid))
        record.warm_right_fraction = float(np.mean(warm_x >= w_mid))

    # Horizon band (bottom 20% of sky pixels by y-coordinate)
    if len(sky_coords) > 0:
        y_sorted = np.sort(y_coords)
        horizon_cutoff = y_sorted[int(0.8 * len(y_sorted))]  # bottom 20%
        horizon_mask = y_coords >= horizon_cutoff

        if np.any(horizon_mask):
            horizon_v = v_vals[horizon_mask]
            horizon_s = s_vals[horizon_mask]
            horizon_warm = warm_mask[horizon_mask]

            record.horizon_brightness_mean = float(np.mean(horizon_v))
            record.horizon_saturation_mean = float(np.mean(horizon_s))
            record.horizon_warm_proportion = float(np.mean(horizon_warm))
            record.horizon_contrast = float(np.std(horizon_v))

        # Upper sky (top 50%)
        upper_cutoff = y_sorted[int(0.5 * len(y_sorted))]
        upper_mask = y_coords < upper_cutoff

        if np.any(upper_mask):
            upper_v = v_vals[upper_mask]
            upper_warm = warm_mask[upper_mask]

            record.upper_brightness_mean = float(np.mean(upper_v))
            record.upper_warm_proportion = float(np.mean(upper_warm))

    return record


def extract_features_batch(
    image_records: list[dict],
    mask_dir: Path = None,
    cache_path: Path = None,
) -> pd.DataFrame:
    """Extract pixel features for a batch of images.

    Args:
        image_records: List of dicts with keys: image_id, site_id, local_path,
                       original_timestamp, original_filename
        mask_dir: Directory containing sky masks
        cache_path: Optional path to cache features incrementally

    Returns:
        DataFrame with one row per image
    """
    records = []
    cache_df = None

    if cache_path and cache_path.exists():
        try:
            cache_df = pd.read_parquet(cache_path)
            logger.info(f"Loaded cache with {len(cache_df)} existing features")
        except Exception as e:
            logger.warning(f"Failed to load cache: {e}")

    processed_ids = set(cache_df['image_id'].tolist()) if cache_df is not None else set()

    for rec_dict in image_records:
        image_id = rec_dict['image_id']
        if image_id in processed_ids:
            logger.debug(f"Skipping cached image: {image_id}")
            continue

        image_path = Path(rec_dict['local_path'])
        if not image_path.exists():
            logger.warning(f"Image not found: {image_path}")
            continue

        # Load mask for this site
        mask = None
        if mask_dir:
            from sunset.masks import load_mask
            mask = load_mask(rec_dict['site_id'], mask_dir)

        try:
            original_timestamp = rec_dict['original_timestamp']
            if isinstance(original_timestamp, str):
                from dateutil.parser import isoparse
                original_timestamp = isoparse(original_timestamp)

            feature_rec = extract_pixel_features(
                image_path=image_path,
                site_id=rec_dict['site_id'],
                image_id=image_id,
                original_timestamp=original_timestamp,
                original_filename=rec_dict['original_filename'],
                mask=mask,
            )
            records.append(feature_rec.to_dict())

            # Incremental cache save every 10 images
            if len(records) % 10 == 0 and cache_path:
                temp_df = pd.DataFrame(records)
                if cache_df is not None:
                    temp_df = pd.concat([cache_df, temp_df], ignore_index=True)
                temp_df.to_parquet(cache_path, index=False)

        except Exception as e:
            logger.error(f"Feature extraction failed for {image_id}: {e}")

    # Final save
    if records:
        new_df = pd.DataFrame(records)
        if cache_df is not None:
            new_df = pd.concat([cache_df, new_df], ignore_index=True)
        if cache_path:
            new_df.to_parquet(cache_path, index=False)
        return new_df
    elif cache_df is not None:
        return cache_df
    else:
        return pd.DataFrame()


def compute_pixel_score(record: PixelFeatureRecord) -> float:
    """Compute a single scalar sunset quality score from pixel features.

    This is a heuristic weighted combination designed to correlate with
    human sunset quality ratings. Weights should be tuned against
    human labels.

    Args:
        record: PixelFeatureRecord

    Returns:
        Score between 0 and 1
    """
    # Heuristic weights (to be tuned against human ratings)
    score = 0.0

    # Warm color presence (primary signal)
    score += 0.30 * min(record.warm_pixel_proportion * 5, 1.0)

    # Saturation of warm colors
    score += 0.20 * min(record.warm_saturation_mean / 200, 1.0)

    # Horizon warm color concentration
    score += 0.15 * min(record.horizon_warm_proportion * 5, 1.0)

    # Horizontal color gradient (structure)
    score += 0.10 * min(record.horizontal_hue_gradient * 10, 1.0)

    # Brightness contrast between horizon and upper sky
    if record.upper_brightness_mean > 0:
        contrast = record.horizon_brightness_mean / (record.upper_brightness_mean + 1e-6)
        score += 0.10 * min(contrast / 3, 1.0)

    # Color diversity (entropy)
    score += 0.05 * min(record.hue_entropy / 5, 1.0)

    # Penalize clipped highlights
    score -= 0.10 * min(record.clipped_pixel_proportion * 10, 1.0)

    return max(0.0, min(1.0, score))


if __name__ == "__main__":
    import logging
    logging.basicConfig(level=logging.INFO)

    # Test with synthetic image
    test_img = Path("data/test_images/valid.jpg")
    if test_img.exists():
        from sunset.masks import SkyMask
        from datetime import datetime
        from zoneinfo import ZoneInfo

        # Create dummy mask (full image)
        mask = SkyMask(
            site_id="test",
            mask_path=Path("data/masks/test_sky_mask.png"),
            image_width=300,
            image_height=200,
        )

        rec = extract_pixel_features(
            image_path=test_img,
            site_id="test",
            image_id="test_001",
            original_timestamp=datetime(2024, 6, 21, 20, 30, tzinfo=ZoneInfo("America/Denver")),
            original_filename="test.jpg",
            mask=mask,
        )

        print(f"Image: {rec.image_id}")
        print(f"Sky pixels: {rec.sky_pixel_count}")
        print(f"Warm proportion: {rec.warm_pixel_proportion:.3f}")
        print(f"Orange: {rec.orange_pixel_proportion:.3f}, Red: {rec.red_pixel_proportion:.3f}, Yellow: {rec.yellow_pixel_proportion:.3f}")
        print(f"Warm saturation mean: {rec.warm_saturation_mean:.1f}")
        print(f"Hue entropy: {rec.hue_entropy:.3f}")
        print(f"Horizon warm: {rec.horizon_warm_proportion:.3f}")
        print(f"Score: {compute_pixel_score(rec):.3f}")
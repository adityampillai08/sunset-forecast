"""Image quality filtering for technical validation.

This module provides basic technical quality checks for downloaded images.
These checks are separate from sunset quality scoring - they only verify
that images are technically valid and usable for analysis.

Do not automatically reject images for being cloudy, dull, or visually
uninteresting - those are valid negative training examples.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)


@dataclass
class QualityCheckResult:
    """Result of image quality checks."""
    valid: bool
    checks: dict[str, bool]
    scores: dict[str, float]
    rejection_reasons: list[str]
    image_width: int
    image_height: int
    file_size_bytes: int
    sha256: str = ""

    def to_dict(self) -> dict:
        return {
            "valid": self.valid,
            "checks": self.checks,
            "scores": self.scores,
            "rejection_reasons": self.rejection_reasons,
            "image_width": self.image_width,
            "image_height": self.image_height,
            "file_size_bytes": self.file_size_bytes,
            "sha256": self.sha256,
        }


# Default quality thresholds
DEFAULT_MIN_DIMENSION = 100  # Minimum width/height in pixels
DEFAULT_MAX_DIMENSION = 10000  # Maximum width/height (sanity check)
DEFAULT_MIN_FILE_SIZE = 1024  # Minimum file size (1 KB)
DEFAULT_MAX_FILE_SIZE = 100 * 1024 * 1024  # Maximum file size (100 MB)
DEFAULT_MIN_MEAN_BRIGHTNESS = 1.0  # Minimum mean pixel value (0-255)
DEFAULT_MAX_MEAN_BRIGHTNESS = 254.0  # Maximum mean pixel value
DEFAULT_MIN_STD_BRIGHTNESS = 2.0  # Minimum standard deviation (avoid blank)
DEFAULT_MAX_CORRUPTION_RATIO = 0.1  # Maximum fraction of corrupted pixels


def check_image_quality(
    image_path: Path,
    min_dimension: int = DEFAULT_MIN_DIMENSION,
    max_dimension: int = DEFAULT_MAX_DIMENSION,
    min_file_size: int = DEFAULT_MIN_FILE_SIZE,
    max_file_size: int = DEFAULT_MAX_FILE_SIZE,
    min_mean_brightness: float = DEFAULT_MIN_MEAN_BRIGHTNESS,
    max_mean_brightness: float = DEFAULT_MAX_MEAN_BRIGHTNESS,
    min_std_brightness: float = DEFAULT_MIN_STD_BRIGHTNESS,
    max_corruption_ratio: float = DEFAULT_MAX_CORRUPTION_RATIO,
) -> QualityCheckResult:
    """Run technical quality checks on an image.

    Args:
        image_path: Path to image file
        min_dimension: Minimum width/height in pixels
        max_dimension: Maximum width/height in pixels
        min_file_size: Minimum file size in bytes
        max_file_size: Maximum file size in bytes
        min_mean_brightness: Minimum mean pixel value (0-255)
        max_mean_brightness: Maximum mean pixel value (0-255)
        min_std_brightness: Minimum standard deviation of pixel values
        max_corruption_ratio: Maximum fraction of corrupted/invalid pixels

    Returns:
        QualityCheckResult with all check results
    """
    checks = {}
    scores = {}
    rejection_reasons = []

    # Check 1: File exists and readable
    try:
        file_size = image_path.stat().st_size
        if file_size == 0:
            checks["file_exists"] = False
            rejection_reasons.append("File is empty (0 bytes)")
            return QualityCheckResult(
                valid=False, checks=checks, scores=scores,
                rejection_reasons=rejection_reasons,
                image_width=0, image_height=0, file_size_bytes=0
            )
        checks["file_exists"] = True
        scores["file_size"] = file_size
    except Exception as e:
        checks["file_exists"] = False
        rejection_reasons.append(f"Cannot access file: {e}")
        return QualityCheckResult(
            valid=False, checks=checks, scores=scores,
            rejection_reasons=rejection_reasons,
            image_width=0, image_height=0, file_size_bytes=0
        )

    # Check 2: File size bounds
    if file_size < min_file_size:
        checks["file_size"] = False
        rejection_reasons.append(f"File too small: {file_size} bytes < {min_file_size}")
    elif file_size > max_file_size:
        checks["file_size"] = False
        rejection_reasons.append(f"File too large: {file_size} bytes > {max_file_size}")
    else:
        checks["file_size"] = True
    scores["file_size"] = file_size

    # Check 3: Image can be opened and decoded
    try:
        with Image.open(image_path) as pil_img:
            pil_img.verify()  # Verify integrity
            width, height = pil_img.size
    except Exception as e:
        checks["decodable"] = False
        rejection_reasons.append(f"Image cannot be decoded: {e}")
        return QualityCheckResult(
            valid=False, checks=checks, scores=scores,
            rejection_reasons=rejection_reasons,
            image_width=0, image_height=0, file_size_bytes=file_size
        )
    checks["decodable"] = True

    # Check 4: Dimension bounds
    if width < min_dimension or height < min_dimension:
        checks["dimensions"] = False
        rejection_reasons.append(f"Image too small: {width}x{height} < {min_dimension}")
    elif width > max_dimension or height > max_dimension:
        checks["dimensions"] = False
        rejection_reasons.append(f"Image too large: {width}x{height} > {max_dimension}")
    else:
        checks["dimensions"] = True
    scores["width"] = width
    scores["height"] = height
    scores["aspect_ratio"] = width / height if height > 0 else 0

    # Check 5: Pixel statistics (using OpenCV for speed)
    try:
        # Read as grayscale for brightness analysis
        img_gray = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
        if img_gray is None:
            # Fallback to PIL
            with Image.open(image_path) as pil_img:
                img_gray = np.array(pil_img.convert('L'))

        if img_gray is None or img_gray.size == 0:
            checks["pixel_data"] = False
            rejection_reasons.append("No pixel data available")
            return QualityCheckResult(
                valid=False, checks=checks, scores=scores,
                rejection_reasons=rejection_reasons,
                image_width=width, image_height=height, file_size_bytes=file_size
            )

        checks["pixel_data"] = True

        # Calculate statistics
        mean_brightness = float(np.mean(img_gray))
        std_brightness = float(np.std(img_gray))
        min_pixel = float(np.min(img_gray))
        max_pixel = float(np.max(img_gray))

        scores["mean_brightness"] = mean_brightness
        scores["std_brightness"] = std_brightness
        scores["min_pixel"] = min_pixel
        scores["max_pixel"] = max_pixel

        # Check 6: Brightness range (not completely black/white)
        if mean_brightness < min_mean_brightness:
            checks["brightness_range"] = False
            rejection_reasons.append(f"Image too dark: mean={mean_brightness:.1f} < {min_mean_brightness}")
        elif mean_brightness > max_mean_brightness:
            checks["brightness_range"] = False
            rejection_reasons.append(f"Image too bright: mean={mean_brightness:.1f} > {max_mean_brightness}")
        else:
            checks["brightness_range"] = True

        # Check 7: Contrast (not blank/uniform)
        if std_brightness < min_std_brightness:
            checks["contrast"] = False
            rejection_reasons.append(f"Image lacks contrast (blank?): std={std_brightness:.1f} < {min_std_brightness}")
        else:
            checks["contrast"] = True

        # Check 8: Corruption detection (NaN, inf, or extreme values)
        # Check for invalid pixel values
        invalid_pixels = np.sum((img_gray < 0) | (img_gray > 255))
        total_pixels = img_gray.size
        corruption_ratio = invalid_pixels / total_pixels if total_pixels > 0 else 1.0

        scores["corruption_ratio"] = corruption_ratio

        if corruption_ratio > max_corruption_ratio:
            checks["corruption"] = False
            rejection_reasons.append(f"High corruption ratio: {corruption_ratio:.3f} > {max_corruption_ratio}")
        else:
            checks["corruption"] = True

    except Exception as e:
        checks["pixel_analysis"] = False
        rejection_reasons.append(f"Pixel analysis failed: {e}")
        logger.warning(f"Pixel analysis failed for {image_path}: {e}")

    # Overall validity
    valid = all(checks.values())

    # Calculate SHA256
    import hashlib
    sha256_hash = hashlib.sha256()
    with open(image_path, 'rb') as f:
        for chunk in iter(lambda: f.read(8192), b''):
            sha256_hash.update(chunk)
    sha256 = sha256_hash.hexdigest()

    return QualityCheckResult(
        valid=valid,
        checks=checks,
        scores=scores,
        rejection_reasons=rejection_reasons,
        image_width=width,
        image_height=height,
        file_size_bytes=file_size,
        sha256=sha256,
    )


def check_duplicate_images(
    image_path: Path,
    reference_hashes: set[str],
    hash_algorithm: str = "sha256"
) -> tuple[bool, str]:
    """Check if an image is a duplicate of already processed images.

    Args:
        image_path: Path to image file
        reference_hashes: Set of known image hashes
        hash_algorithm: Hash algorithm to use

    Returns:
        Tuple of (is_duplicate, hash_value)
    """
    import hashlib

    hasher = hashlib.new(hash_algorithm)
    with open(image_path, 'rb') as f:
        for chunk in iter(lambda: f.read(8192), b''):
            hasher.update(chunk)
    file_hash = hasher.hexdigest()

    is_duplicate = file_hash in reference_hashes
    return is_duplicate, file_hash


def filter_images_by_quality(
    image_records: list,
    quality_threshold: float = 0.0,
    check_duplicates: bool = True,
    min_dimension: int = DEFAULT_MIN_DIMENSION,
    max_dimension: int = DEFAULT_MAX_DIMENSION,
    min_file_size: int = DEFAULT_MIN_FILE_SIZE,
    max_file_size: int = DEFAULT_MAX_FILE_SIZE,
    min_mean_brightness: float = DEFAULT_MIN_MEAN_BRIGHTNESS,
    max_mean_brightness: float = DEFAULT_MAX_MEAN_BRIGHTNESS,
    min_std_brightness: float = DEFAULT_MIN_STD_BRIGHTNESS,
    max_corruption_ratio: float = DEFAULT_MAX_CORRUPTION_RATIO,
) -> tuple[list, list]:
    """Filter a list of image records by technical quality.

    Args:
        image_records: List of objects with local_path attribute
        quality_threshold: Minimum quality score (not used yet, for future)
        check_duplicates: Whether to check for duplicate images
        ... other thresholds passed to check_image_quality

    Returns:
        Tuple of (valid_records, rejected_records)
    """
    valid = []
    rejected = []
    seen_hashes = set()

    for record in image_records:
        if not hasattr(record, 'local_path') or not record.local_path:
            rejected.append((record, "No local path"))
            continue

        path = Path(record.local_path)
        if not path.exists():
            rejected.append((record, "File does not exist"))
            continue

        # Quality checks
        result = check_image_quality(
            path,
            min_dimension=min_dimension,
            max_dimension=max_dimension,
            min_file_size=min_file_size,
            max_file_size=max_file_size,
            min_mean_brightness=min_mean_brightness,
            max_mean_brightness=max_mean_brightness,
            min_std_brightness=min_std_brightness,
            max_corruption_ratio=max_corruption_ratio,
        )

        if not result.valid:
            rejected.append((record, result.rejection_reasons))
            continue

        # Duplicate check
        if check_duplicates:
            is_dup, file_hash = check_duplicate_images(path, seen_hashes)
            if is_dup:
                rejected.append((record, f"Duplicate image (hash: {file_hash[:16]}...)"))
                continue
            seen_hashes.add(file_hash)

        # Add quality info to record
        if hasattr(record, '__dict__'):
            record.quality_checks = result.to_dict()

        valid.append(record)

    return valid, rejected


if __name__ == "__main__":
    import logging
    logging.basicConfig(level=logging.INFO)

    # Test with a non-existent file
    result = check_image_quality(Path("nonexistent.jpg"))
    print(f"Non-existent: valid={result.valid}, reasons={result.rejection_reasons}")

    # Test with a valid file (if any exist)
    test_dir = Path("data/raw/images")
    if test_dir.exists():
        for ext in ['.jpg', '.jpeg', '.png']:
            for img in test_dir.rglob(f'*{ext}'):
                result = check_image_quality(img)
                print(f"{img.name}: valid={result.valid}, {result.scores}")
                if not result.valid:
                    print(f"  Rejected: {result.rejection_reasons}")
                break
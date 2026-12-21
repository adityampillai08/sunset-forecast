"""Image discovery and download pipeline for sunset prediction.

This module provides a modular image acquisition system that can work with:
- Official PhenoCam image archives (when access is available)
- Locally supplied test images
- Future alternative image providers

The pipeline separates:
1. Image discovery (finding available images)
2. Image metadata parsing (extracting timestamps)
3. Sunset window selection (filtering by time)
4. Downloading (with retries, validation, resume)
5. Manifest recording (persistent tracking)
"""

from __future__ import annotations

import hashlib
import logging
import os
import shutil
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Callable, Optional
from urllib.parse import urljoin

import pandas as pd
import requests
from PIL import Image
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from sunset.sun import get_timezone
from sunset.windows import SunsetWindow, is_timestamp_in_window

logger = logging.getLogger(__name__)


@dataclass
class ImageRecord:
    """Metadata for a single image."""
    image_id: str
    site_id: str
    original_filename: str
    source_url: str
    source_provider: str
    original_timestamp: datetime
    timestamp_timezone: str
    timestamp_utc: datetime
    sunset_time: datetime
    sunset_azimuth: float
    window_start: datetime
    window_end: datetime
    local_path: Optional[Path] = None
    file_size_bytes: Optional[int] = None
    image_width: Optional[int] = None
    image_height: Optional[int] = None
    sha256: Optional[str] = None
    download_status: str = "pending"  # pending, downloading, downloaded, failed, skipped
    validation_status: str = "pending"  # pending, valid, invalid, corrupted
    window_valid: Optional[bool] = None  # True if correctly in window, False if misselected
    window_valid_reason: Optional[str] = None  # Reason if not valid
    error_message: str = ""

    def to_dict(self) -> dict:
        """Convert to dictionary for DataFrame storage."""
        d = {
            "image_id": self.image_id,
            "site_id": self.site_id,
            "original_filename": self.original_filename,
            "source_url": self.source_url,
            "source_provider": self.source_provider,
            "original_timestamp": self.original_timestamp.isoformat(),
            "timestamp_timezone": self.timestamp_timezone,
            "timestamp_utc": self.timestamp_utc.isoformat(),
            "sunset_time": self.sunset_time.isoformat(),
            "sunset_azimuth": self.sunset_azimuth,
            "window_start": self.window_start.isoformat(),
            "window_end": self.window_end.isoformat(),
            "local_path": str(self.local_path) if self.local_path else None,
            "file_size_bytes": self.file_size_bytes,
            "image_width": self.image_width,
            "image_height": self.image_height,
            "sha256": self.sha256,
            "download_status": self.download_status,
            "validation_status": self.validation_status,
            "window_valid": self.window_valid,
            "window_valid_reason": self.window_valid_reason,
            "error_message": self.error_message,
        }
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "ImageRecord":
        """Create from dictionary."""
        from dateutil.parser import isoparse

        local_path = d.get("local_path")
        if local_path:
            local_path = Path(local_path)

        return cls(
            image_id=d["image_id"],
            site_id=d["site_id"],
            original_filename=d["original_filename"],
            source_url=d["source_url"],
            source_provider=d["source_provider"],
            original_timestamp=isoparse(d["original_timestamp"]),
            timestamp_timezone=d["timestamp_timezone"],
            timestamp_utc=isoparse(d["timestamp_utc"]),
            sunset_time=isoparse(d["sunset_time"]),
            sunset_azimuth=float(d["sunset_azimuth"]),
            window_start=isoparse(d["window_start"]),
            window_end=isoparse(d["window_end"]),
            local_path=local_path,
            file_size_bytes=d.get("file_size_bytes"),
            image_width=d.get("image_width"),
            image_height=d.get("image_height"),
            sha256=d.get("sha256"),
            download_status=d.get("download_status", "pending"),
            validation_status=d.get("validation_status", "pending"),
            window_valid=d.get("window_valid"),
            window_valid_reason=d.get("window_valid_reason"),
            error_message=d.get("error_message", ""),
        )


class ImageProvider:
    """Base class for image providers."""

    def discover_images(
        self,
        site_id: str,
        lat: float,
        lon: float,
        window: SunsetWindow,
        max_images: Optional[int] = None
    ) -> list[ImageRecord]:
        """Discover available images for a site and sunset window.

        Args:
            site_id: Site identifier
            lat: Site latitude
            lon: Site longitude
            window: Sunset window to search
            max_images: Maximum images to return

        Returns:
            List of ImageRecord objects (not yet downloaded)
        """
        raise NotImplementedError

    def get_download_url(self, record: ImageRecord) -> str:
        """Get the download URL for an image record."""
        return record.source_url

    def validate_response(self, response: requests.Response, record: ImageRecord) -> bool:
        """Validate HTTP response before saving."""
        return response.status_code == 200


class PhenoCamArchiveProvider(ImageProvider):
    """Provider for PhenoCam Network archived images via public URLs.

    Uses the public archive URL pattern:
    /data/archive/<site>/<yyyy>/<mm>/<filename>.jpg

    Filenames use FIXED UTC-5 offset (local standard time) regardless of DST.
    """

    def __init__(
        self,
        base_url: str = "https://phenocam.nau.edu",
        session: Optional[requests.Session] = None
    ):
        self.base_url = base_url.rstrip('/')
        self.session = session or requests.Session()
        self.session.headers.update({'User-Agent': 'Mozilla/5.0'})

    def discover_images(
        self,
        site_id: str,
        lat: float,
        lon: float,
        window: SunsetWindow,
        max_images: Optional[int] = None
    ) -> list[ImageRecord]:
        """Discover PhenoCam images by fetching the browse page.

        Uses /webcam/browse/<site>/<yyyy>/<mm>/<dd>/ to find all images for a day.
        Then filters by the sunset window.
        """
        from zoneinfo import ZoneInfo
        import re

        records = []

        # Navigate to the date's browse page
        date = window.date.date()
        browse_url = f"{self.base_url}/webcam/browse/{site_id}/{date.year}/{date.month:02d}/{date.day:02d}/"

        try:
            resp = self.session.get(browse_url, timeout=30)
            if resp.status_code != 200:
                logger.warning(f"Browse page returned {resp.status_code} for {site_id} {date}")
                return records

            html = resp.text
        except Exception as e:
            logger.error(f"Failed to fetch browse page: {e}")
            return records

        # Parse image filenames from browse page
        # Pattern: /data/thumbnails/<site>/<yyyy>/<mm>/<filename>.jpg
        img_pattern = r'/data/thumbnails/([^/"]+)/(\d{4})/(\d{2})/([^/"]+?_\d{4}_\d{2}_\d{2}_\d{6})\.jpg'
        matches = re.findall(img_pattern, html)

        for m in matches:
            site_dir, year, month, filename_base = m
            filename = f"{filename_base}.jpg"

            # Extract time from filename: site_yyyy_mm_dd_hhmmss.jpg
            time_match = re.search(r'_(\d{6})\.jpg$', filename)
            if not time_match:
                continue

            time_str = time_match.group(1)
            hour = int(time_str[:2])
            minute = int(time_str[2:4])
            second = int(time_str[4:6])

            # Parse local time from filename (uses FIXED UTC-5, no DST)
            # This is the key insight: filenames always use UTC-5 offset
            file_local_time = datetime(date.year, date.month, date.day, hour, minute, second)

            # Convert to UTC: UTC = local + 5 (for UTC-5)
            file_utc_time = file_local_time.replace(tzinfo=ZoneInfo("UTC")) + pd.Timedelta(hours=5)

            # Build archive URL
            archive_url = f"{self.base_url}/data/archive/{site_id}/{year}/{month}/{filename}"

            # Check if in window
            # Note: window uses site's timezone, but filenames use fixed UTC-5
            # For harvardhemlock2, the timezone is America/New_York (UTC-4 in summer, UTC-5 in winter)
            # To match filenames, we need to compare using UTC-5 consistently

            # Convert window bounds to fixed UTC-5 for comparison
            file_time_utc5 = file_local_time.replace(tzinfo=ZoneInfo("UTC")) - pd.Timedelta(hours=5)

            if not is_timestamp_in_window(
                file_local_time.replace(tzinfo=ZoneInfo(window.timezone)),
                window
            ):
                # Also check with fixed UTC-5 offset
                # Create a comparison timestamp in the window's timezone
                window_start_est = window.window_start.astimezone(ZoneInfo(window.timezone))
                window_end_est = window.window_end.astimezone(ZoneInfo(window.timezone))

                # For files that use fixed UTC-5, we need to check if they fall within
                # the window when interpreted as UTC-5, not DST-adjusted time
                # This is a simplification - the proper approach would be to know which sites use which offset

                # For harvardhemlock2 and similar EST-use sites:
                # Check if file_local_time is within the window
                if not (window.window_start.replace(tzinfo=None) <= file_local_time <= window.window_end.replace(tzinfo=None)):
                    continue

            # Create record
            record = ImageRecord(
                image_id=filename_base,  # filename_base already contains site and date
                site_id=site_id,
                original_filename=filename,
                source_url=archive_url,
                source_provider="phenocam_archive_direct",
                original_timestamp=file_local_time.replace(tzinfo=ZoneInfo("UTC")),  # Store as UTC
                timestamp_timezone="UTC",  # Filenames use fixed UTC-5, stored as UTC
                timestamp_utc=file_utc_time,
                sunset_time=window.sunset_time,
                sunset_azimuth=window.sunset_azimuth,
                window_start=window.window_start,
                window_end=window.window_end,
            )
            records.append(record)

            if max_images and len(records) >= max_images:
                break

        return sorted(records, key=lambda r: r.timestamp_utc)

    def get_download_url(self, record: ImageRecord) -> str:
        """Get the full archive URL for an image."""
        return record.source_url


class LocalImageProvider(ImageProvider):
    """Provider for locally available test images."""

    def __init__(self, base_dir: Path):
        self.base_dir = Path(base_dir)

    def discover_images(
        self,
        site_id: str,
        lat: float,
        lon: float,
        window: SunsetWindow,
        max_images: Optional[int] = None
    ) -> list[ImageRecord]:
        """Find local images matching the sunset window."""
        site_dir = self.base_dir / site_id
        if not site_dir.exists():
            return []

        records = []
        extensions = {'.jpg', '.jpeg', '.png', '.tif', '.tiff'}

        for ext in extensions:
            for img_path in site_dir.rglob(f'*{ext}'):
                timestamp = self._parse_filename_timestamp(img_path.name)
                if timestamp is None:
                    continue

                # Assume local images are in site's timezone
                tz = window.timezone
                from zoneinfo import ZoneInfo
                ts_local = timestamp.replace(tzinfo=ZoneInfo(tz))

                # Check if in window
                if not is_timestamp_in_window(ts_local, window):
                    continue

                # Convert to UTC
                ts_utc = ts_local.astimezone(ZoneInfo("UTC"))

                record = ImageRecord(
                    image_id=f"{site_id}_{img_path.stem}",
                    site_id=site_id,
                    original_filename=img_path.name,
                    source_url=img_path.as_uri(),
                    source_provider="local",
                    original_timestamp=ts_local,
                    timestamp_timezone=tz,
                    timestamp_utc=ts_utc,
                    sunset_time=window.sunset_time,
                    sunset_azimuth=window.sunset_azimuth,
                    window_start=window.window_start,
                    window_end=window.window_end,
                )
                records.append(record)

                if max_images and len(records) >= max_images:
                    break
            if max_images and len(records) >= max_images:
                break

        return sorted(records, key=lambda r: r.original_timestamp)

    def _parse_filename_timestamp(self, filename: str) -> Optional[datetime]:
        """Parse timestamp from filename."""
        import re
        patterns = [
            r'(\d{4})-(\d{2})-(\d{2})[_-](\d{2})-(\d{2})-(\d{2})',
            r'(\d{4})(\d{2})(\d{2})[_-](\d{2})(\d{2})(\d{2})',
        ]
        for pattern in patterns:
            match = re.search(pattern, filename)
            if match:
                g = match.groups()
                try:
                    return datetime(int(g[0]), int(g[1]), int(g[2]), int(g[3]), int(g[4]), int(g[5]))
                except (ValueError, IndexError):
                    continue
        return None

    def get_download_url(self, record: ImageRecord) -> str:
        """For local provider, return file path."""
        return record.source_url


class PhenoCamProvider(ImageProvider):
    """Provider for PhenoCam Network images.

    NOTE: As of Phase 1, PhenoCam archive access requires authentication
    and the API endpoints return HTTP 500. This class is a template
    for when official access is restored.
    """

    def __init__(
        self,
        base_url: str = "https://phenocam.unh.edu",
        session: Optional[requests.Session] = None,
        username: Optional[str] = None,
        password: Optional[str] = None
    ):
        self.base_url = base_url.rstrip('/')
        self.session = session or requests.Session()
        self.authenticated = False

        if username and password:
            self._authenticate(username, password)

    def _authenticate(self, username: str, password: str) -> bool:
        """Authenticate with PhenoCam (placeholder)."""
        logger.warning("PhenoCam authentication not implemented - API endpoints return 500")
        return False

    def discover_images(
        self,
        site_id: str,
        lat: float,
        lon: float,
        window: SunsetWindow,
        max_images: Optional[int] = None
    ) -> list[ImageRecord]:
        """Discover PhenoCam images for a sunset window.

        Currently not functional due to API limitations.
        """
        logger.warning("PhenoCam image discovery not available - API endpoints return 500")
        return []


def create_session(
    retries: int = 3,
    backoff_factor: float = 1.0,
    timeout: int = 30
) -> requests.Session:
    """Create a requests session with retry logic."""
    session = requests.Session()
    retry_strategy = Retry(
        total=retries,
        backoff_factor=backoff_factor,
        status_forcelist=[429, 500, 502, 503, 504],
        allowed_methods=["HEAD", "GET", "OPTIONS"]
    )
    adapter = HTTPAdapter(max_retries=retry_strategy)
    session.mount("http://", adapter)
    session.mount("https://", adapter)
    session.timeout = timeout
    return session


def download_image(
    record: ImageRecord,
    output_dir: Path,
    session: Optional[requests.Session] = None,
    provider: Optional[ImageProvider] = None,
    dry_run: bool = False,
    overwrite: bool = False,
    validate: bool = True
) -> ImageRecord:
    """Download a single image with validation and retries.

    Args:
        record: ImageRecord to download
        output_dir: Base output directory
        session: Requests session (created if None)
        provider: ImageProvider for URL resolution
        dry_run: If True, only simulate download
        overwrite: If True, re-download existing files
        validate: If True, validate image after download

    Returns:
        Updated ImageRecord with download results
    """
    if session is None:
        session = create_session()

    if provider is None:
        provider = LocalImageProvider(Path("."))

    # Determine local file path
    site_dir = output_dir / record.site_id / record.original_timestamp.strftime("%Y-%m-%d")
    site_dir.mkdir(parents=True, exist_ok=True)
    local_path = site_dir / record.original_filename

    # Check if already downloaded
    if local_path.exists() and not overwrite:
        if validate:
            validation = validate_image(local_path)
            if validation["valid"]:
                record.local_path = local_path
                record.file_size_bytes = validation["file_size"]
                record.image_width = validation["width"]
                record.image_height = validation["height"]
                record.sha256 = validation["sha256"]
                record.download_status = "skipped"
                record.validation_status = "valid"
                return record
            else:
                logger.warning(f"Existing file failed validation: {local_path}")
        else:
            record.local_path = local_path
            record.download_status = "skipped"
            return record

    # Dry run - just show what would be downloaded
    if dry_run:
        record.download_status = "dry_run"
        record.local_path = local_path
        return record

    # Download
    record.download_status = "downloading"
    url = provider.get_download_url(record)

    try:
        # Stream download to handle large files
        with session.get(url, stream=True, timeout=60) as response:
            if not provider.validate_response(response, record):
                record.download_status = "failed"
                record.error_message = f"HTTP {response.status_code}"
                return record

            # Write to temporary file first
            temp_path = local_path.with_suffix(local_path.suffix + ".tmp")
            with open(temp_path, 'wb') as f:
                for chunk in response.iter_content(chunk_size=8192):
                    if chunk:
                        f.write(chunk)

            # Atomic move
            temp_path.replace(local_path)

        record.local_path = local_path
        record.download_status = "downloaded"

        # Validate
        if validate:
            validation = validate_image(local_path)
            if validation["valid"]:
                record.file_size_bytes = validation["file_size"]
                record.image_width = validation["width"]
                record.image_height = validation["height"]
                record.sha256 = validation["sha256"]
                record.validation_status = "valid"
            else:
                record.validation_status = "invalid"
                record.error_message = validation.get("error", "Validation failed")
                logger.warning(f"Downloaded file failed validation: {local_path}")

    except Exception as e:
        record.download_status = "failed"
        record.error_message = str(e)
        logger.error(f"Download failed for {record.image_id}: {e}")

    return record


def validate_image(image_path: Path) -> dict:
    """Validate an image file.

    Returns dict with:
    - valid: bool
    - file_size: int
    - width: int
    - height: int
    - sha256: str
    - error: str (if invalid)
    """
    result = {
        "valid": False,
        "file_size": 0,
        "width": 0,
        "height": 0,
        "sha256": "",
        "error": ""
    }

    try:
        # Check file exists and has size
        if not image_path.exists():
            result["error"] = "File does not exist"
            return result

        file_size = image_path.stat().st_size
        if file_size == 0:
            result["error"] = "File is empty"
            return result

        result["file_size"] = file_size

        # Try to open with PIL
        with Image.open(image_path) as img:
            img.verify()  # Verify integrity
            width, height = img.size

            if width == 0 or height == 0:
                result["error"] = "Image has zero dimensions"
                return result

            result["width"] = width
            result["height"] = height

        # Calculate SHA256
        sha256_hash = hashlib.sha256()
        with open(image_path, 'rb') as f:
            for chunk in iter(lambda: f.read(8192), b''):
                sha256_hash.update(chunk)
        result["sha256"] = sha256_hash.hexdigest()

        result["valid"] = True

    except Exception as e:
        result["error"] = str(e)

    return result


class ImageManifest:
    """Persistent manifest for image acquisition tracking."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._df: Optional[pd.DataFrame] = None
        self._loaded = False

    def load(self) -> pd.DataFrame:
        """Load manifest from disk."""
        if self.path.exists():
            self._df = pd.read_parquet(self.path)
            self._loaded = True
            logger.info(f"Loaded manifest with {len(self._df)} records from {self.path}")
        else:
            self._df = pd.DataFrame(columns=[
                "image_id", "site_id", "original_filename", "source_url",
                "source_provider", "original_timestamp", "timestamp_timezone",
                "timestamp_utc", "sunset_time", "sunset_azimuth", "window_start",
                "window_end", "local_path", "file_size_bytes", "image_width",
                "image_height", "sha256", "download_status", "validation_status",
                "window_valid", "window_valid_reason", "error_message"
            ])
            self._loaded = True
            logger.info(f"Created new empty manifest at {self.path}")
        return self._df

    def save(self) -> None:
        """Save manifest to disk atomically."""
        if not self._loaded:
            raise RuntimeError("Manifest not loaded")

        temp_path = self.path.with_suffix(self.path.suffix + ".tmp")
        self._df.to_parquet(temp_path, index=False)
        temp_path.replace(self.path)
        logger.info(f"Saved manifest with {len(self._df)} records to {self.path}")

    def add_records(self, records: list[ImageRecord]) -> int:
        """Add new records, avoiding duplicates by image_id."""
        if not self._loaded:
            self.load()

        new_records = []
        existing_ids = set(self._df["image_id"].tolist()) if len(self._df) > 0 else set()

        for record in records:
            if record.image_id not in existing_ids:
                new_records.append(record.to_dict())
                existing_ids.add(record.image_id)
            else:
                logger.debug(f"Skipping duplicate image_id: {record.image_id}")

        if new_records:
            new_df = pd.DataFrame(new_records)
            self._df = pd.concat([self._df, new_df], ignore_index=True)
            logger.info(f"Added {len(new_records)} new records to manifest")

        return len(new_records)

    def update_record(self, record: ImageRecord) -> bool:
        """Update an existing record in the manifest."""
        if not self._loaded:
            self.load()

        mask = self._df["image_id"] == record.image_id
        if mask.any():
            # Update each column individually to avoid index alignment issues
            record_dict = record.to_dict()
            for col, val in record_dict.items():
                if col in self._df.columns:
                    self._df.loc[mask, col] = val
            return True
        return False

    def get_pending_downloads(self, statuses: Optional[list[str]] = None) -> list[ImageRecord]:
        """Get records that need downloading."""
        if not self._loaded:
            self.load()

        if statuses is None:
            statuses = ["pending", "downloading", "failed"]

        mask = self._df["download_status"].isin(statuses)
        return [ImageRecord.from_dict(row) for _, row in self._df[mask].iterrows()]

    def get_valid_images(self) -> list[ImageRecord]:
        """Get successfully downloaded and validated images."""
        if not self._loaded:
            self.load()

        mask = (self._df["download_status"] == "downloaded") & \
               (self._df["validation_status"] == "valid")
        return [ImageRecord.from_dict(row) for _, row in self._df[mask].iterrows()]

    def get_records_for_rating(self, limit: int = 50) -> list[ImageRecord]:
        """Get a representative sample of valid images for rating."""
        if not self._loaded:
            self.load()

        valid = self.get_valid_images()
        # Sort by site and date for diversity
        valid.sort(key=lambda r: (r.site_id, r.original_timestamp))

        # Select up to limit, preferring diversity across sites
        selected = []
        site_counts = {}
        for record in valid:
            count = site_counts.get(record.site_id, 0)
            if count < max(1, limit // 4):  # Max per site
                selected.append(record)
                site_counts[record.site_id] = count + 1
            if len(selected) >= limit:
                break

        return selected


def download_images_for_window(
    site_id: str,
    lat: float,
    lon: float,
    window: SunsetWindow,
    output_dir: Path,
    manifest: ImageManifest,
    provider: Optional[ImageProvider] = None,
    session: Optional[requests.Session] = None,
    max_images: Optional[int] = None,
    dry_run: bool = False,
    overwrite: bool = False,
    validate: bool = True
) -> dict:
    """Download all images for a single sunset window.

    Args:
        site_id: Site identifier
        lat: Site latitude
        lon: Site longitude
        window: Sunset window
        output_dir: Base output directory for images
        manifest: ImageManifest to update
        provider: ImageProvider (defaults to LocalImageProvider)
        session: Requests session
        max_images: Maximum images to download
        dry_run: If True, only simulate
        overwrite: If True, re-download existing
        validate: If True, validate images

    Returns:
        Dict with counts: discovered, downloaded, skipped, failed
    """
    if provider is None:
        provider = LocalImageProvider(output_dir.parent / "raw" / "images")

    if session is None:
        session = create_session()

    # Discover images
    discovered = provider.discover_images(site_id, lat, lon, window, max_images)
    logger.info(f"Discovered {len(discovered)} images for {site_id} on {window.date.date()}")

    # Add to manifest
    manifest.add_records(discovered)

    counts = {"discovered": len(discovered), "downloaded": 0, "skipped": 0, "failed": 0}

    # Download each image
    for record in discovered:
        if max_images and counts["downloaded"] >= max_images:
            break

        updated = download_image(
            record, output_dir, session, provider, dry_run, overwrite, validate
        )

        # Update manifest
        manifest.update_record(updated)

        if updated.download_status == "downloaded":
            counts["downloaded"] += 1
        elif updated.download_status == "skipped":
            counts["skipped"] += 1
        elif updated.download_status == "failed":
            counts["failed"] += 1
        elif updated.download_status == "dry_run":
            counts["skipped"] += 1  # Count dry runs as skipped

    # Save manifest
    manifest.save()

    logger.info(f"Window download complete: {counts}")
    return counts


if __name__ == "__main__":
    import logging
    logging.basicConfig(level=logging.INFO)

    # Test with local provider
    from datetime import datetime
    from sunset.windows import calculate_sunset_window
    from pathlib import Path

    output_dir = Path("data/interim/downloaded")
    manifest_path = Path("data/interim/image_manifest.parquet")

    manifest = ImageManifest(manifest_path)
    manifest.load()

    # Create a test window
    window = calculate_sunset_window("test-site", 40.0, -105.0, datetime(2024, 6, 21))

    # Test with local provider (no actual images)
    provider = LocalImageProvider(Path("data/raw/images"))
    session = create_session()

    counts = download_images_for_window(
        "test-site", 40.0, -105.0, window, output_dir, manifest,
        provider=provider, session=session, max_images=5, dry_run=True
    )
    print(f"Test download counts: {counts}")
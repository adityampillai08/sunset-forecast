"""PhenoCam site metadata system.

This module provides:
- A verified site metadata schema
- Functions to load/save site tables from Parquet
- Filtering utilities for US sites, observation duration, camera orientation
- Provisional site data for development when PhenoCam API is unavailable
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Optional

import pandas as pd

logger = logging.getLogger(__name__)

# Schema version for site table
SITE_TABLE_VERSION = "1.0"

# Site filter criteria (from PLAN.md)
MIN_YEARS = 2
MAX_INTERVAL_MIN = 30
SUNSET_AZIMUTH_LOW = 240  # degrees (west/southwest)
SUNSET_AZIMUTH_HIGH = 300  # degrees
MIN_SKY_FRACTION = 0.30  # 30% of frame


@dataclass
class SiteRecord:
    """Represents a single camera site with metadata.

    Fields with _source suffix indicate the provenance of the data.
    Verification status: official, verified, manual, unverified
    Camera orientation source: official_metadata, photo_estimated, inferred, unknown
    """
    site_id: str
    site_name: str
    latitude: float
    longitude: float
    elevation_m: Optional[float] = None
    timezone: Optional[str] = None
    country: str = "US"
    camera_azimuth: Optional[float] = None
    camera_orientation_source: str = "unknown"
    observation_start: Optional[date] = None
    observation_end: Optional[date] = None
    metadata_source: str = "unknown"
    verification_status: str = "unverified"
    sky_fraction: Optional[float] = None
    image_interval_min: Optional[int] = None
    # Additional fields for tracking
    keep: bool = False
    sky_mask_region: str = ""
    notes: str = ""

    def to_dict(self) -> dict:
        """Convert to dictionary for DataFrame storage."""
        return {
            "site_id": self.site_id,
            "site_name": self.site_name,
            "latitude": self.latitude,
            "longitude": self.longitude,
            "elevation_m": self.elevation_m,
            "timezone": self.timezone,
            "country": self.country,
            "camera_azimuth": self.camera_azimuth,
            "camera_orientation_source": self.camera_orientation_source,
            "observation_start": self.observation_start,
            "observation_end": self.observation_end,
            "metadata_source": self.metadata_source,
            "verification_status": self.verification_status,
            "sky_fraction": self.sky_fraction,
            "image_interval_min": self.image_interval_min,
            "keep": self.keep,
            "sky_mask_region": self.sky_mask_region,
            "notes": self.notes,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "SiteRecord":
        """Create from dictionary."""
        # Handle date parsing
        obs_start = d.get("observation_start")
        if isinstance(obs_start, str):
            obs_start = pd.to_datetime(obs_start).date()
        elif pd.isna(obs_start):
            obs_start = None

        obs_end = d.get("observation_end")
        if isinstance(obs_end, str):
            obs_end = pd.to_datetime(obs_end).date()
        elif pd.isna(obs_end):
            obs_end = None

        return cls(
            site_id=d["site_id"],
            site_name=d["site_name"],
            latitude=float(d["latitude"]),
            longitude=float(d["longitude"]),
            elevation_m=float(d["elevation_m"]) if pd.notna(d.get("elevation_m")) else None,
            timezone=d.get("timezone"),
            country=d.get("country", "US"),
            camera_azimuth=float(d["camera_azimuth"]) if pd.notna(d.get("camera_azimuth")) else None,
            camera_orientation_source=d.get("camera_orientation_source", "unknown"),
            observation_start=obs_start,
            observation_end=obs_end,
            metadata_source=d.get("metadata_source", "unknown"),
            verification_status=d.get("verification_status", "unverified"),
            sky_fraction=float(d["sky_fraction"]) if pd.notna(d.get("sky_fraction")) else None,
            image_interval_min=int(d["image_interval_min"]) if pd.notna(d.get("image_interval_min")) else None,
            keep=bool(d.get("keep", False)),
            sky_mask_region=d.get("sky_mask_region", ""),
            notes=d.get("notes", ""),
        )


def get_provisional_sites() -> list[SiteRecord]:
    """Return the 8 provisional candidate sites from Phase 0.

    These sites were manually identified from public PhenoCam documentation.
    They are NOT fetched from an official API and their metadata is UNVERIFIED.

    Returns:
        List of SiteRecord objects with verification_status='manual'
    """
    sites = [
        SiteRecord(
            site_id="grand-canyon",
            site_name="Grand Canyon (South Rim)",
            latitude=36.0566,
            longitude=-112.1252,
            elevation_m=2100,
            timezone="America/Phoenix",
            country="US",
            camera_azimuth=270.0,
            camera_orientation_source="manual",
            observation_start=date(2008, 1, 1),
            observation_end=date(2023, 12, 31),
            metadata_source="phenocam_public_docs",
            verification_status="manual",
            sky_fraction=0.5,
            image_interval_min=30,
            notes="Provisional: camera azimuth estimated from public PhenoCam documentation. Clear western horizon, high elevation."
        ),
        SiteRecord(
            site_id="niwot-ridge",
            site_name="Niwot Ridge, CO (Alpine)",
            latitude=40.0544,
            longitude=-105.5833,
            elevation_m=3050,
            timezone="America/Denver",
            country="US",
            camera_azimuth=265.0,
            camera_orientation_source="manual",
            observation_start=date(2010, 1, 1),
            observation_end=date(2023, 12, 31),
            metadata_source="phenocam_public_docs",
            verification_status="manual",
            sky_fraction=0.6,
            image_interval_min=30,
            notes="Provisional: camera azimuth estimated from public PhenoCam documentation. Alpine site, good sky visibility."
        ),
        SiteRecord(
            site_id="mojave",
            site_name="Mojave Desert, CA",
            latitude=35.0333,
            longitude=-115.4750,
            elevation_m=900,
            timezone="America/Los_Angeles",
            country="US",
            camera_azimuth=280.0,
            camera_orientation_source="manual",
            observation_start=date(2012, 1, 1),
            observation_end=date(2023, 12, 31),
            metadata_source="phenocam_public_docs",
            verification_status="manual",
            sky_fraction=0.7,
            image_interval_min=30,
            notes="Provisional: camera azimuth estimated from public PhenoCam documentation. Desert, minimal obstructions."
        ),
        SiteRecord(
            site_id="valles-caldera",
            site_name="Valles Caldera, NM",
            latitude=35.9000,
            longitude=-106.5000,
            elevation_m=2600,
            timezone="America/Denver",
            country="US",
            camera_azimuth=275.0,
            camera_orientation_source="manual",
            observation_start=date(2011, 1, 1),
            observation_end=date(2023, 12, 31),
            metadata_source="phenocam_public_docs",
            verification_status="manual",
            sky_fraction=0.6,
            image_interval_min=30,
            notes="Provisional: camera azimuth estimated from public PhenoCam documentation. Wide valley view west."
        ),
        SiteRecord(
            site_id="rocksprings",
            site_name="Rock Springs, WY",
            latitude=41.5800,
            longitude=-109.2200,
            elevation_m=1900,
            timezone="America/Denver",
            country="US",
            camera_azimuth=285.0,
            camera_orientation_source="manual",
            observation_start=date(2013, 1, 1),
            observation_end=date(2023, 12, 31),
            metadata_source="phenocam_public_docs",
            verification_status="manual",
            sky_fraction=0.5,
            image_interval_min=30,
            notes="Provisional: camera azimuth estimated from public PhenoCam documentation. High plains, good western view."
        ),
        SiteRecord(
            site_id="sevilleta",
            site_name="Sevilleta NWR, NM",
            latitude=34.3500,
            longitude=-106.8833,
            elevation_m=1500,
            timezone="America/Denver",
            country="US",
            camera_azimuth=270.0,
            camera_orientation_source="manual",
            observation_start=date(2009, 1, 1),
            observation_end=date(2023, 12, 31),
            metadata_source="phenocam_public_docs",
            verification_status="manual",
            sky_fraction=0.7,
            image_interval_min=30,
            notes="Provisional: camera azimuth estimated from public PhenoCam documentation. Grassland, unobstructed west."
        ),
        SiteRecord(
            site_id="jornada",
            site_name="Jornada Basin, NM",
            latitude=32.5200,
            longitude=-106.7300,
            elevation_m=1300,
            timezone="America/Denver",
            country="US",
            camera_azimuth=275.0,
            camera_orientation_source="manual",
            observation_start=date(2010, 1, 1),
            observation_end=date(2023, 12, 31),
            metadata_source="phenocam_public_docs",
            verification_status="manual",
            sky_fraction=0.6,
            image_interval_min=30,
            notes="Provisional: camera azimuth estimated from public PhenoCam documentation. Desert basin, clear horizon."
        ),
        SiteRecord(
            site_id="santa-rita",
            site_name="Santa Rita Experimental Range, AZ",
            latitude=31.9107,
            longitude=-110.8355,
            elevation_m=1200,
            timezone="America/Phoenix",
            country="US",
            camera_azimuth=280.0,
            camera_orientation_source="manual",
            observation_start=date(2008, 1, 1),
            observation_end=date(2023, 12, 31),
            metadata_source="phenocam_public_docs",
            verification_status="manual",
            sky_fraction=0.5,
            image_interval_min=30,
            notes="Provisional: camera azimuth estimated from public PhenoCam documentation. Sonoran desert, good sky."
        ),
    ]
    return sites


def validate_site_record(site: SiteRecord) -> list[str]:
    """Validate a site record and return list of errors (empty if valid)."""
    errors = []

    if not site.site_id or not isinstance(site.site_id, str):
        errors.append("site_id is required and must be a string")

    if not site.site_name or not isinstance(site.site_name, str):
        errors.append("site_name is required and must be a string")

    if not -90 <= site.latitude <= 90:
        errors.append(f"latitude must be between -90 and 90, got {site.latitude}")

    if not -180 <= site.longitude <= 180:
        errors.append(f"longitude must be between -180 and 180, got {site.longitude}")

    if site.elevation_m is not None and site.elevation_m < -500:
        errors.append(f"elevation_m unrealistic: {site.elevation_m}")

    if site.camera_azimuth is not None and not (0 <= site.camera_azimuth <= 360):
        errors.append(f"camera_azimuth must be 0-360, got {site.camera_azimuth}")

    if site.sky_fraction is not None and not (0 <= site.sky_fraction <= 1):
        errors.append(f"sky_fraction must be 0-1, got {site.sky_fraction}")

    if site.image_interval_min is not None and site.image_interval_min <= 0:
        errors.append(f"image_interval_min must be positive, got {site.image_interval_min}")

    valid_verification = {"official", "verified", "manual", "unverified"}
    if site.verification_status not in valid_verification:
        errors.append(f"verification_status must be one of {valid_verification}, got {site.verification_status}")

    valid_orientation_source = {"official_metadata", "photo_estimated", "inferred", "unknown", "manual"}
    if site.camera_orientation_source not in valid_orientation_source:
        errors.append(f"camera_orientation_source must be one of {valid_orientation_source}, got {site.camera_orientation_source}")

    return errors


def sites_to_dataframe(sites: list[SiteRecord]) -> pd.DataFrame:
    """Convert list of SiteRecord to DataFrame with consistent column order."""
    columns = [
        "site_id", "site_name", "latitude", "longitude", "elevation_m",
        "timezone", "country", "camera_azimuth", "camera_orientation_source",
        "observation_start", "observation_end", "metadata_source",
        "verification_status", "sky_fraction", "image_interval_min",
        "keep", "sky_mask_region", "notes"
    ]
    df = pd.DataFrame([s.to_dict() for s in sites])
    # Ensure all columns exist
    for col in columns:
        if col not in df.columns:
            df[col] = None
    return df[columns]


def dataframe_to_sites(df: pd.DataFrame) -> list[SiteRecord]:
    """Convert DataFrame to list of SiteRecord objects."""
    return [SiteRecord.from_dict(row) for _, row in df.iterrows()]


def filter_us_sites(df: pd.DataFrame) -> pd.DataFrame:
    """Filter for continental US sites."""
    return df[
        (df["country"] == "US") &
        (df["latitude"] >= 25) & (df["latitude"] <= 50) &
        (df["longitude"] >= -125) & (df["longitude"] <= -65)
    ].copy()


def filter_by_duration(df: pd.DataFrame, min_years: int = MIN_YEARS) -> pd.DataFrame:
    """Filter sites with sufficient observation duration."""
    if "observation_start" not in df.columns or "observation_end" not in df.columns:
        logger.warning("observation_start/end columns missing, skipping duration filter")
        return df

    df = df.copy()
    df["observation_start"] = pd.to_datetime(df["observation_start"], errors="coerce")
    df["observation_end"] = pd.to_datetime(df["observation_end"], errors="coerce")

    # Calculate duration in years
    df["duration_years"] = (
        (df["observation_end"] - df["observation_start"]).dt.days / 365.25
    )

    filtered = df[df["duration_years"] >= min_years].copy()
    filtered.drop(columns=["duration_years"], inplace=True)
    return filtered


def filter_by_interval(df: pd.DataFrame, max_interval_min: int = MAX_INTERVAL_MIN) -> pd.DataFrame:
    """Filter sites by image interval."""
    if "image_interval_min" not in df.columns:
        logger.warning("image_interval_min column missing, skipping interval filter")
        return df

    return df[df["image_interval_min"] <= max_interval_min].copy()


def filter_by_camera_orientation(
    df: pd.DataFrame,
    azimuth_low: int = SUNSET_AZIMUTH_LOW,
    azimuth_high: int = SUNSET_AZIMUTH_HIGH,
    require_verified: bool = False
) -> pd.DataFrame:
    """Filter sites by camera orientation.

    Args:
        df: Site DataFrame
        azimuth_low: Minimum camera azimuth (degrees)
        azimuth_high: Maximum camera azimuth (degrees)
        require_verified: If True, only keep sites with verified orientation source

    Returns:
        Filtered DataFrame
    """
    if "camera_azimuth" not in df.columns:
        logger.warning("camera_azimuth column missing, skipping orientation filter")
        return df

    df = df.copy()
    # Only filter if we have azimuth data
    has_azimuth = df["camera_azimuth"].notna()

    if require_verified:
        # Only keep verified official orientations
        verified = df["camera_orientation_source"].isin(["official_metadata", "photo_estimated"])
        mask = has_azimuth & verified & (df["camera_azimuth"] >= azimuth_low) & (df["camera_azimuth"] <= azimuth_high)
    else:
        # Include all sites with azimuth in range (including manual)
        mask = has_azimuth & (df["camera_azimuth"] >= azimuth_low) & (df["camera_azimuth"] <= azimuth_high)

    # Also keep sites without azimuth data (unknown orientation) for manual review
    unknown_azimuth = ~has_azimuth
    return df[mask | unknown_azimuth].copy()


def load_site_table(path: Path) -> list[SiteRecord]:
    """Load site table from Parquet file."""
    if not path.exists():
        raise FileNotFoundError(f"Site table not found: {path}")

    df = pd.read_parquet(path)
    logger.info(f"Loaded {len(df)} sites from {path}")
    return dataframe_to_sites(df)


def save_site_table(sites: list[SiteRecord], path: Path) -> None:
    """Save site table to Parquet file."""
    path.parent.mkdir(parents=True, exist_ok=True)

    df = sites_to_dataframe(sites)
    # Add schema version as attribute
    df.attrs["schema_version"] = SITE_TABLE_VERSION

    df.to_parquet(path, index=False)
    logger.info(f"Saved {len(df)} sites to {path}")


def build_site_table(
    output_path: Optional[Path] = None,
    use_provisional: bool = True,
    verify_online: bool = False
) -> pd.DataFrame:
    """Build and save the site table.

    Args:
        output_path: Where to save the Parquet file.
        use_provisional: If True, include the 8 provisional Phase 0 sites.
        verify_online: If True, attempt to fetch from PhenoCam API (currently fails).

    Returns:
        The site table DataFrame.
    """
    if output_path is None:
        output_path = Path("data/raw/sites.parquet")

    all_sites = []

    if use_provisional:
        logger.info("Loading provisional Phase 0 sites...")
        provisional = get_provisional_sites()
        for site in provisional:
            errors = validate_site_record(site)
            if errors:
                logger.warning(f"Provisional site {site.site_id} validation errors: {errors}")
            else:
                all_sites.append(site)
        logger.info(f"Added {len(provisional)} provisional sites")

    if verify_online:
        logger.info("Attempting to fetch PhenoCam site list from network...")
        try:
            online_sites = fetch_phenocam_sites()
            logger.info(f"Fetched {len(online_sites)} sites from PhenoCam")
            # Merge with provisional, preferring online data
            # (Implementation would merge by site_id)
        except Exception as e:
            logger.warning(f"Failed to fetch PhenoCam sites: {e}")

    df = sites_to_dataframe(all_sites)
    save_site_table(all_sites, output_path)

    return df


def fetch_phenocam_sites(retry_delay: float = 2.0, max_retries: int = 3) -> pd.DataFrame:
    """Fetch the PhenoCam site list from the network.

    NOTE: As of Phase 1 investigation, all known PhenoCam API endpoints return
    HTTP 500 or require authentication. This function is kept for future use
    when official access is restored.

    Args:
        retry_delay: Seconds to wait between retries.
        max_retries: Maximum number of retry attempts.

    Returns:
        DataFrame of all PhenoCam sites.

    Raises:
        RuntimeError: If all known endpoints fail.
    """
    import time
    import requests
    from urllib3.util.retry import Retry
    from urllib3.exceptions import HTTPError

    # Known PhenoCam endpoints (all currently failing)
    endpoints = [
        "https://phenocam.unh.edu/webcam/network/table/",
        "https://phenocam.unh.edu/webcam/network/download/",
        "https://phenocam.unh.edu/webcam/tools/api/",
        "https://phenocam.nau.edu/webcam/network/table/",
    ]

    session = requests.Session()
    retries = Retry(total=max_retries, backoff_factor=retry_delay)
    session.mount("https://", requests.adapters.HTTPAdapter(max_retries=retries))

    last_error = None
    for url in endpoints:
        for attempt in range(max_retries):
            try:
                logger.info(f"Trying {url} (attempt {attempt + 1})")
                response = session.get(url, timeout=30, verify=False)
                response.raise_for_status()

                # Try to parse as CSV or HTML table
                try:
                    df = pd.read_csv(pd.io.common.StringIO(response.text))
                except Exception:
                    # Try HTML table
                    tables = pd.read_html(response.text)
                    if tables:
                        df = tables[0]
                    else:
                        continue

                session.close()
                logger.info(f"Successfully fetched {len(df)} sites from {url}")
                return df

            except (requests.RequestException, HTTPError) as e:
                last_error = e
                logger.warning(f"Failed to fetch {url}: {e}")
                if attempt < max_retries - 1:
                    time.sleep(retry_delay * (attempt + 1))

    session.close()
    raise RuntimeError(f"All PhenoCam endpoints failed. Last error: {last_error}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    # Build site table with provisional sites
    df = build_site_table()
    print(f"Built site table with {len(df)} sites")
    print(df[["site_id", "site_name", "latitude", "longitude", "camera_azimuth", "verification_status"]].to_string())
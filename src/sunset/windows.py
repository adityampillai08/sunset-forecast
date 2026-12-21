"""Sunset window generation for image acquisition.

This module calculates the sunset photography window for a given site and date.
The window defines the time range during which sunset images should be captured.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Optional

from sunset.sun import calculate_sunset_time, calculate_solar_azimuth

logger = logging.getLogger(__name__)


@dataclass
class SunsetWindow:
    """Sunset photography window for a site and date.

    All times are timezone-aware datetimes in the site's local timezone.
    """
    site_id: str
    date: datetime  # Date component only, timezone-naive
    sunset_time: datetime  # Timezone-aware sunset time
    sunset_azimuth: float  # Solar azimuth at sunset (degrees, clockwise from north)
    window_start: datetime  # Timezone-aware start of photography window
    window_end: datetime  # Timezone-aware end of photography window
    window_start_utc: datetime  # UTC equivalent of window_start
    window_end_utc: datetime  # UTC equivalent of window_end
    timezone: str  # IANA timezone identifier

    def to_dict(self) -> dict:
        """Convert to dictionary for storage."""
        return {
            "site_id": self.site_id,
            "date": self.date.date().isoformat(),
            "sunset_time": self.sunset_time.isoformat(),
            "sunset_azimuth": self.sunset_azimuth,
            "window_start": self.window_start.isoformat(),
            "window_end": self.window_end.isoformat(),
            "window_start_utc": self.window_start_utc.isoformat(),
            "window_end_utc": self.window_end_utc.isoformat(),
            "timezone": self.timezone,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "SunsetWindow":
        """Create from dictionary."""
        from dateutil.parser import isoparse

        return cls(
            site_id=d["site_id"],
            date=isoparse(d["date"]),
            sunset_time=isoparse(d["sunset_time"]),
            sunset_azimuth=float(d["sunset_azimuth"]),
            window_start=isoparse(d["window_start"]),
            window_end=isoparse(d["window_end"]),
            window_start_utc=isoparse(d["window_start_utc"]),
            window_end_utc=isoparse(d["window_end_utc"]),
            timezone=d["timezone"],
        )


# Default window configuration
DEFAULT_WINDOW_BEFORE_MIN = 20  # Minutes before sunset
DEFAULT_WINDOW_AFTER_MIN = 40   # Minutes after sunset


def calculate_sunset_window(
    site_id: str,
    lat: float,
    lon: float,
    date: datetime,
    tz: Optional[str] = None,
    before_min: int = DEFAULT_WINDOW_BEFORE_MIN,
    after_min: int = DEFAULT_WINDOW_AFTER_MIN
) -> SunsetWindow:
    """Calculate the sunset photography window for a site and date.

    Args:
        site_id: Site identifier
        lat: Latitude in decimal degrees
        lon: Longitude in decimal degrees
        date: Date for the window (time component ignored)
        tz: Optional timezone string. If None, determined from coordinates.
        before_min: Minutes before sunset to start window
        after_min: Minutes after sunset to end window

    Returns:
        SunsetWindow with all calculated times

    Raises:
        ValueError: If coordinates are invalid or sun doesn't set
    """
    from sunset.sun import get_timezone
    from zoneinfo import ZoneInfo

    if tz is None:
        tz = get_timezone(lat, lon)

    # Calculate sunset time and azimuth
    sunset_time = calculate_sunset_time(lat, lon, date, tz)
    sunset_azimuth = calculate_solar_azimuth(lat, lon, sunset_time)

    # Calculate window boundaries
    window_start = sunset_time - timedelta(minutes=before_min)
    window_end = sunset_time + timedelta(minutes=after_min)

    # Convert to UTC
    window_start_utc = window_start.astimezone(ZoneInfo("UTC"))
    window_end_utc = window_end.astimezone(ZoneInfo("UTC"))

    logger.debug(
        f"Sunset window for {site_id} on {date.date()}: "
        f"{window_start} to {window_end} ({tz}), sunset at {sunset_time}, "
        f"azimuth {sunset_azimuth:.1f}°"
    )

    return SunsetWindow(
        site_id=site_id,
        date=date,
        sunset_time=sunset_time,
        sunset_azimuth=sunset_azimuth,
        window_start=window_start,
        window_end=window_end,
        window_start_utc=window_start_utc,
        window_end_utc=window_end_utc,
        timezone=tz,
    )


def calculate_sunset_windows_for_period(
    site_id: str,
    lat: float,
    lon: float,
    start_date: datetime,
    end_date: datetime,
    tz: Optional[str] = None,
    before_min: int = DEFAULT_WINDOW_BEFORE_MIN,
    after_min: int = DEFAULT_WINDOW_AFTER_MIN
) -> list[SunsetWindow]:
    """Calculate sunset windows for a date range.

    Args:
        site_id: Site identifier
        lat: Latitude in decimal degrees
        lon: Longitude in decimal degrees
        start_date: Start date (inclusive)
        end_date: End date (inclusive)
        tz: Optional timezone string
        before_min: Minutes before sunset
        after_min: Minutes after sunset

    Returns:
        List of SunsetWindow objects, one per day
    """
    from datetime import date as date_cls

    windows = []
    current = start_date

    while current <= end_date:
        try:
            window = calculate_sunset_window(
                site_id, lat, lon, current, tz, before_min, after_min
            )
            windows.append(window)
        except ValueError as e:
            logger.warning(f"No sunset window for {site_id} on {current.date()}: {e}")

        # Move to next day
        current = datetime(
            current.year, current.month, current.day
        ) + timedelta(days=1)

    return windows


def is_timestamp_in_window(
    timestamp: datetime,
    window: SunsetWindow,
    tz: Optional[str] = None
) -> bool:
    """Check if a timestamp falls within a sunset window.

    Args:
        timestamp: Timezone-aware or naive datetime to check
        window: SunsetWindow to check against
        tz: Timezone of timestamp if naive (defaults to window timezone)

    Returns:
        True if timestamp is within [window_start, window_end]
    """
    from zoneinfo import ZoneInfo

    if timestamp.tzinfo is None:
        if tz is None:
            tz = window.timezone
        timestamp = timestamp.replace(tzinfo=ZoneInfo(tz))

    # Convert to same timezone as window for comparison
    timestamp_local = timestamp.astimezone(window.window_start.tzinfo)

    return window.window_start <= timestamp_local <= window.window_end


def get_window_config() -> dict:
    """Get current window configuration."""
    return {
        "before_min": DEFAULT_WINDOW_BEFORE_MIN,
        "after_min": DEFAULT_WINDOW_AFTER_MIN,
    }


if __name__ == "__main__":
    import logging
    logging.basicConfig(level=logging.DEBUG)

    # Test with Denver
    from datetime import datetime
    window = calculate_sunset_window(
        "test-denver", 39.7392, -104.9903, datetime(2024, 6, 21)
    )
    print(f"Site: {window.site_id}")
    print(f"Date: {window.date.date()}")
    print(f"Sunset: {window.sunset_time}")
    print(f"Azimuth: {window.sunset_azimuth:.1f}°")
    print(f"Window: {window.window_start} to {window.window_end}")
    print(f"Window UTC: {window.window_start_utc} to {window.window_end_utc}")
    print(f"Timezone: {window.timezone}")
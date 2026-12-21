"""Solar position calculations using pvlib.

This module provides functions for calculating sunset times, solar azimuth,
and solar elevation for any location on Earth. All times are returned as
timezone-aware datetime objects.

Uses pvlib for solar position calculations and zoneinfo (Python 3.9+) or
backports for timezone handling.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Optional, Tuple, Union

import numpy as np
import pandas as pd
from pvlib import solarposition

logger = logging.getLogger(__name__)

# Type alias for clarity
Coordinate = Tuple[float, float]  # (latitude, longitude)
TimeInput = Union[datetime, pd.DatetimeIndex]


@dataclass
class SolarPosition:
    """Solar position at a given time.

    Attributes:
        timestamp: UTC timestamp of the position
        elevation: Solar elevation angle in degrees
        azimuth: Solar azimuth angle in degrees (clockwise from north)
    """
    timestamp: datetime
    elevation: float
    azimuth: float


def get_timezone(lat: float, lon: float) -> str:
    """Get the IANA timezone identifier for a location.

    Uses the timezone_finder equivalent logic: find timezone from lon/lat.

    Args:
        lat: Latitude in decimal degrees (-90 to 90)
        lon: Longitude in decimal degrees (-180 to 180)

    Returns:
        IANA timezone identifier string (e.g., 'America/New_York')

    Raises:
        ValueError: If coordinates are invalid
    """
    _validate_coordinates(lat, lon)

    from zoneinfo import ZoneInfo
    import timezonefinder

    tf = timezonefinder.TimezoneFinder()
    tz_name = tf.timezone_at(lng=lon, lat=lat)

    if tz_name is None:
        raise ValueError(f"Could not determine timezone for lat={lat}, lon={lon}")

    return tz_name


def _validate_coordinates(lat: float, lon: float) -> None:
    """Validate latitude and longitude values.

    Args:
        lat: Latitude in decimal degrees
        lon: Longitude in decimal degrees

    Raises:
        ValueError: If coordinates are out of valid range
    """
    if not -90 <= lat <= 90:
        raise ValueError(f"Latitude must be between -90 and 90, got {lat}")
    if not -180 <= lon <= 180:
        raise ValueError(f"Longitude must be between -180 and 180, got {lon}")


def _get_solar_position(lat: float, lon: float, time: TimeInput) -> pd.DataFrame:
    """Internal helper to get solar position using pvlib.

    Args:
        lat: Latitude in decimal degrees
        lon: Longitude in decimal degrees
        time: Timezone-aware datetime or DatetimeIndex

    Returns:
        DataFrame with solar position data
    """
    return solarposition.get_solarposition(time, lat, lon)


def _extract_scalar(result: Union[pd.Series, pd.DataFrame], column: str) -> float:
    """Extract a scalar value from pvlib result.

    pvlib returns Series for single timestamps, DataFrame for DatetimeIndex.

    Args:
        result: Result from get_solarposition
        column: Column name to extract

    Returns:
        Scalar float value
    """
    if isinstance(result, pd.DataFrame):
        return float(result[column].iloc[0])
    else:
        # Single timestamp returns a Series
        return float(result[column])


def calculate_sunset_time(
    lat: float,
    lon: float,
    date: datetime,
    tz: Optional[str] = None
) -> datetime:
    """Calculate the sunset time for a location and date.

    Uses pvlib's solar position calculations to find when the sun
    reaches 0 degrees elevation (sunset).

    Args:
        lat: Latitude in decimal degrees
        lon: Longitude in decimal degrees
        date: Date (time component is ignored)
        tz: Optional timezone string. If None, determined from coordinates.

    Returns:
        Timezone-aware datetime of sunset in local time

    Raises:
        ValueError: If coordinates are invalid or sun never sets
    """
    _validate_coordinates(lat, lon)

    if tz is None:
        tz = get_timezone(lat, lon)

    from zoneinfo import ZoneInfo

    # Create a time range to search for sunset
    # Sunset typically occurs 5-8 PM local time
    local_date = date.replace(tzinfo=ZoneInfo(tz))

    # Search from 15:00 to 21:00 local time
    # pd.date_range will infer timezone from start/end which already have it
    times = pd.date_range(
        start=local_date.replace(hour=15, minute=0),
        end=local_date.replace(hour=21, minute=0),
        freq='1min'
    )

    # Calculate solar position for the time range
    solpos = _get_solar_position(lat, lon, times)

    # Find when elevation crosses zero (sunset)
    # Elevation going from positive to negative
    elevations = solpos['apparent_elevation'].values

    # Find the index where elevation is closest to zero and decreasing
    sunset_idx = None
    for i in range(len(elevations) - 1):
        if elevations[i] > 0 and elevations[i + 1] <= 0:
            sunset_idx = i
            break

    if sunset_idx is None:
        # Check if sun never sets (polar night)
        if elevations[-1] < 0:
            raise ValueError(f"Sun never rises on {date.date()} at lat={lat}, lon={lon}")
        else:
            raise ValueError(f"Sun never sets on {date.date()} at lat={lat}, lon={lon}")

    sunset_time = times[sunset_idx]
    logger.debug(f"Calculated sunset: {sunset_time} for lat={lat}, lon={lon}")

    return sunset_time


def calculate_solar_azimuth(
    lat: float,
    lon: float,
    time: datetime,
    tz: Optional[str] = None
) -> float:
    """Calculate the solar azimuth angle at a given time.

    Args:
        lat: Latitude in decimal degrees
        lon: Longitude in decimal degrees
        time: Timezone-aware datetime (or naive datetime in the given timezone)
        tz: Optional timezone string. Required if time is naive.

    Returns:
        Solar azimuth angle in degrees (clockwise from north)

    Raises:
        ValueError: If coordinates are invalid
    """
    _validate_coordinates(lat, lon)

    if time.tzinfo is None:
        if tz is None:
            raise ValueError("Timezone required for naive datetime")
        from zoneinfo import ZoneInfo
        time = time.replace(tzinfo=ZoneInfo(tz))

    solpos = _get_solar_position(lat, lon, time)
    azimuth = _extract_scalar(solpos, 'azimuth')

    logger.debug(f"Calculated azimuth: {azimuth:.2f}° at {time} for lat={lat}, lon={lon}")

    return azimuth


def calculate_solar_elevation(
    lat: float,
    lon: float,
    time: datetime,
    tz: Optional[str] = None
) -> float:
    """Calculate the solar elevation angle at a given time.

    Args:
        lat: Latitude in decimal degrees
        lon: Longitude in decimal degrees
        time: Timezone-aware datetime (or naive datetime in the given timezone)
        tz: Optional timezone string. Required if time is naive.

    Returns:
        Solar elevation angle in degrees

    Raises:
        ValueError: If coordinates are invalid
    """
    _validate_coordinates(lat, lon)

    if time.tzinfo is None:
        if tz is None:
            raise ValueError("Timezone required for naive datetime")
        from zoneinfo import ZoneInfo
        time = time.replace(tzinfo=ZoneInfo(tz))

    solpos = _get_solar_position(lat, lon, time)
    elevation = _extract_scalar(solpos, 'apparent_elevation')

    logger.debug(f"Calculated elevation: {elevation:.2f}° at {time} for lat={lat}, lon={lon}")

    return elevation


def get_solar_position(
    lat: float,
    lon: float,
    time: datetime,
    tz: Optional[str] = None
) -> SolarPosition:
    """Get both elevation and azimuth in one call.

    Args:
        lat: Latitude in decimal degrees
        lon: Longitude in decimal degrees
        time: Timezone-aware datetime (or naive datetime in the given timezone)
        tz: Optional timezone string. Required if time is naive.

    Returns:
        SolarPosition dataclass with all position data
    """
    return SolarPosition(
        timestamp=time,
        elevation=calculate_solar_elevation(lat, lon, time, tz),
        azimuth=calculate_solar_azimuth(lat, lon, time, tz)
    )


def calculate_sunset_azimuth(
    lat: float,
    lon: float,
    date: datetime,
    tz: Optional[str] = None
) -> Tuple[datetime, float]:
    """Calculate sunset time and azimuth simultaneously.

    This is useful for the ray sampling in feature engineering:
    1. Find sunset time
    2. Get azimuth at sunset (which varies by ~60° through the year in US)

    Args:
        lat: Latitude in decimal degrees
        lon: Longitude in decimal degrees
        date: Date for sunset calculation
        tz: Optional timezone string

    Returns:
        Tuple of (sunset_time, azimuth_degrees)

    Raises:
        ValueError: If sun does not set on that date
    """
    sunset_time = calculate_sunset_time(lat, lon, date, tz)
    azimuth = calculate_solar_azimuth(lat, lon, sunset_time)

    return sunset_time, azimuth
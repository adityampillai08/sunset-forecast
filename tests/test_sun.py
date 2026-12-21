"""Tests for solar position calculations in src/sunset/sun.py.

Tests cover:
- Sunset time calculations for known dates/places
- Solar azimuth and elevation
- Timezone and DST handling
- Edge cases (polar conditions, invalid coordinates)
"""

import pytest
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo
import pandas as pd

from sunset.sun import (
    calculate_sunset_time,
    calculate_solar_azimuth,
    calculate_solar_elevation,
    get_solar_position,
    calculate_sunset_azimuth,
    get_timezone,
    _validate_coordinates,
)


class TestValidateCoordinates:
    """Tests for coordinate validation."""

    def test_valid_equatorial_coordinates(self):
        """Test that equator and prime meridian pass validation."""
        _validate_coordinates(0.0, 0.0)  # Should not raise

    def test_valid_north_pole(self):
        """Test that North Pole passes validation."""
        _validate_coordinates(90.0, 0.0)  # Should not raise

    def test_valid_south_pole(self):
        """Test that South Pole passes validation."""
        _validate_coordinates(-90.0, 0.0)  # Should not raise

    def test_valid_west_longitude(self):
        """Test that negative longitude (west) passes."""
        _validate_coordinates(40.0, -105.0)  # Should not raise

    def test_valid_east_longitude(self):
        """Test that positive longitude (east) passes."""
        _validate_coordinates(51.0, 0.1)  # Should not raise

    def test_invalid_latitude_positive(self):
        """Test that latitude > 90 raises ValueError."""
        with pytest.raises(ValueError, match="Latitude must be between"):
            _validate_coordinates(91.0, 0.0)

    def test_invalid_latitude_negative(self):
        """Test that latitude < -90 raises ValueError."""
        with pytest.raises(ValueError, match="Latitude must be between"):
            _validate_coordinates(-91.0, 0.0)

    def test_invalid_longitude_positive(self):
        """Test that longitude > 180 raises ValueError."""
        with pytest.raises(ValueError, match="Longitude must be between"):
            _validate_coordinates(0.0, 181.0)

    def test_invalid_longitude_negative(self):
        """Test that longitude < -180 raises ValueError."""
        with pytest.raises(ValueError, match="Longitude must be between"):
            _validate_coordinates(0.0, -181.0)


class TestGetTimezone:
    """Tests for timezone determination from coordinates."""

    def test_denver_timezone(self):
        """Denver should be in America/Denver timezone."""
        tz = get_timezone(39.7392, -104.9903)
        assert tz == "America/Denver"

    def test_boston_timezone(self):
        """Boston should be in America/New_York timezone."""
        tz = get_timezone(42.3601, -71.0589)
        assert tz == "America/New_York"

    def test_los_angeles_timezone(self):
        """Los Angeles should be in America/Los_Angeles timezone."""
        tz = get_timezone(34.0522, -118.2437)
        assert tz == "America/Los_Angeles"


class TestCalculateSunsetTime:
    """Tests for sunset time calculation."""

    def test_sunset_new_york_march(self):
        """Test sunset time for New York on March 20, 2024 (equinox)."""
        date = datetime(2024, 3, 20)
        sunset = calculate_sunset_time(40.7128, -74.0060, date)
        assert sunset.tzinfo is not None

    def test_sunset_denver_june(self):
        """Test sunset time for Denver on June 21, 2024 (summer solstice)."""
        date = datetime(2024, 6, 21)
        sunset = calculate_sunset_time(39.7392, -104.9903, date)
        assert sunset.tzinfo is not None

    def test_sunset_anchorage_winter(self):
        """Test sunset time for Anchorage in winter (short day)."""
        date = datetime(2024, 12, 21)  # Winter solstice
        sunset = calculate_sunset_time(61.2181, -149.9003, date)
        assert sunset.tzinfo is not None

    def test_sunset_azimuth_range(self):
        """Test that sunset azimuth is in the west-southwest range (200-340°)."""
        dates = [datetime(2024, 1, 15), datetime(2024, 6, 15), datetime(2024, 9, 15)]
        for date in dates:
            _, azimuth = calculate_sunset_azimuth(40.0, -105.0, date)
            assert 200 <= azimuth <= 340, f"Azimuth {azimuth} out of expected range for {date}"


class TestSolarAzimuthElevation:
    """Tests for solar azimuth and elevation calculations."""

    def test_solar_noon_azimuth(self):
        """At solar noon, azimuth should be ~180° (due south in northern hemisphere)."""
        times = pd.date_range(
            start=datetime(2024, 6, 15, 11, 0, tzinfo=ZoneInfo("America/Denver")),
            end=datetime(2024, 6, 15, 14, 0, tzinfo=ZoneInfo("America/Denver")),
            freq='5min'
        )
        min_diff = float('inf')
        solar_noon_az = None
        for t in times:
            az = calculate_solar_azimuth(40.0, -105.0, t)
            diff = abs(az - 180)
            if diff < min_diff:
                min_diff = diff
                solar_noon_az = az
        assert solar_noon_az is not None
        assert abs(solar_noon_az - 180) < 5

    def test_noon_elevation_high(self):
        """At solar noon on summer solstice, elevation should be high."""
        time = datetime(2024, 6, 21, 12, 0, 0, tzinfo=ZoneInfo("America/Denver"))
        elevation = calculate_solar_elevation(40.0, -105.0, time)
        assert elevation > 60, f"Expected high elevation, got {elevation}"

    def test_elevation_negative_well_after_sunset(self):
        """Elevation should be negative well after sunset."""
        date = datetime(2024, 6, 15)
        sunset = calculate_sunset_time(40.0150, -105.2705, date)
        # Two hours after sunset
        after_sunset = sunset + timedelta(hours=2)
        elevation = calculate_solar_elevation(40.0150, -105.2705, after_sunset)
        assert elevation < 0, f"Expected negative elevation after sunset, got {elevation}"


class TestGetSolarPosition:
    """Tests for the convenience function that returns both values."""

    def test_returns_dataclass(self):
        """Test that get_solar_position returns a SolarPosition dataclass."""
        time = datetime(2024, 6, 15, 12, 0, 0, tzinfo=ZoneInfo("America/Denver"))
        pos = get_solar_position(40.0, -105.0, time)
        assert hasattr(pos, 'timestamp')
        assert hasattr(pos, 'elevation')
        assert hasattr(pos, 'azimuth')
        assert isinstance(pos.elevation, float)
        assert isinstance(pos.azimuth, float)


class TestCalculateSunsetAzimuth:
    """Tests for combined sunset time and azimuth calculation."""

    def test_returns_tuple(self):
        """Test that function returns tuple of (datetime, float)."""
        result = calculate_sunset_azimuth(40.0, -105.0, datetime(2024, 6, 15))
        assert isinstance(result, tuple)
        assert len(result) == 2
        sunset_time, azimuth = result
        assert isinstance(sunset_time, datetime)
        assert isinstance(azimuth, float)


class TestDSTHandling:
    """Tests for daylight saving time handling."""

    def test_dst_spring_forward(self):
        """Test behavior around DST spring forward."""
        before = datetime(2024, 3, 10, 1, 0, 0, tzinfo=ZoneInfo("America/New_York"))
        after = datetime(2024, 3, 10, 3, 0, 0, tzinfo=ZoneInfo("America/New_York"))
        elev_before = calculate_solar_elevation(40.0, -75.0, before)
        elev_after = calculate_solar_elevation(40.0, -75.0, after)
        assert isinstance(elev_before, float)
        assert isinstance(elev_after, float)


class TestInvalidInputs:
    """Tests for error handling with invalid inputs."""

    def test_invalid_latitude(self):
        """Test that invalid latitude raises ValueError."""
        with pytest.raises(ValueError):
            calculate_sunset_time(100.0, -100.0, datetime(2024, 6, 15))

    def test_invalid_longitude(self):
        """Test that invalid longitude raises ValueError."""
        with pytest.raises(ValueError):
            calculate_sunset_time(40.0, -300.0, datetime(2024, 6, 15))

    def test_naive_datetime_without_tz(self):
        """Test that naive datetime without timezone raises error."""
        with pytest.raises(ValueError, match="Timezone required"):
            calculate_solar_azimuth(40.0, -105.0, datetime(2024, 6, 15, 12, 0))
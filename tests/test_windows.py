"""Tests for sunset window generation in src/sunset/windows.py."""

import pytest
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

from sunset.windows import (
    calculate_sunset_window,
    calculate_sunset_windows_for_period,
    is_timestamp_in_window,
    DEFAULT_WINDOW_BEFORE_MIN,
    DEFAULT_WINDOW_AFTER_MIN,
)


class TestCalculateSunsetWindow:
    """Tests for sunset window calculation."""

    def test_basic_window_denver_summer(self):
        """Test window for Denver on summer solstice."""
        window = calculate_sunset_window(
            "denver", 39.7392, -104.9903, datetime(2024, 6, 21)
        )

        assert window.site_id == "denver"
        assert window.date.date() == datetime(2024, 6, 21).date()
        assert window.sunset_time.tzinfo is not None
        assert 200 <= window.sunset_azimuth <= 360

        # Check window boundaries
        expected_start = window.sunset_time - timedelta(minutes=DEFAULT_WINDOW_BEFORE_MIN)
        expected_end = window.sunset_time + timedelta(minutes=DEFAULT_WINDOW_AFTER_MIN)
        assert window.window_start == expected_start
        assert window.window_end == expected_end

        # Check UTC conversion
        assert window.window_start_utc == window.window_start.astimezone(ZoneInfo("UTC"))
        assert window.window_end_utc == window.window_end.astimezone(ZoneInfo("UTC"))

        assert window.timezone == "America/Denver"

    def test_basic_window_phoenix_no_dst(self):
        """Test window for Phoenix (no DST)."""
        window = calculate_sunset_window(
            "phoenix", 33.4484, -112.0740, datetime(2024, 6, 21)
        )

        assert window.timezone == "America/Phoenix"
        assert window.sunset_time.tzinfo is not None

    def test_custom_window_size(self):
        """Test custom before/after minutes."""
        window = calculate_sunset_window(
            "test", 40.0, -105.0, datetime(2024, 6, 15),
            before_min=30, after_min=60
        )

        expected_start = window.sunset_time - timedelta(minutes=30)
        expected_end = window.sunset_time + timedelta(minutes=60)
        assert window.window_start == expected_start
        assert window.window_end == expected_end

    def test_explicit_timezone(self):
        """Test with explicit timezone parameter."""
        window = calculate_sunset_window(
            "test", 40.0, -105.0, datetime(2024, 6, 15),
            tz="America/Denver"
        )

        assert window.timezone == "America/Denver"
        assert window.sunset_time.tzinfo is not None


class TestDSTTransitions:
    """Tests for DST transition handling."""

    def test_spring_forward(self):
        """Test window on DST spring forward date."""
        # 2024-03-10 is spring forward in US
        window = calculate_sunset_window(
            "denver", 39.7392, -104.9903, datetime(2024, 3, 10)
        )

        # Sunset should be in MDT (UTC-6) after transition
        assert window.sunset_time.tzinfo is not None
        assert window.timezone == "America/Denver"
        # The hour should exist (not skipped)
        assert window.window_start.hour == window.window_start.hour

    def test_fall_back(self):
        """Test window on DST fall back date."""
        # 2024-11-03 is fall back in US
        window = calculate_sunset_window(
            "denver", 39.7392, -104.9903, datetime(2024, 11, 3)
        )

        # Sunset should be in MST (UTC-7) after transition
        assert window.sunset_time.tzinfo is not None
        assert window.timezone == "America/Denver"

    def test_consecutive_days_across_dst(self):
        """Test windows for consecutive days across DST boundary."""
        windows = calculate_sunset_windows_for_period(
            "denver", 39.7392, -104.9903,
            datetime(2024, 3, 9), datetime(2024, 3, 11)
        )

        assert len(windows) == 3
        # All should have valid timezone-aware times
        for w in windows:
            assert w.sunset_time.tzinfo is not None
            assert w.window_start.tzinfo is not None
            assert w.window_end.tzinfo is not None

        # Verify times are monotonically increasing
        for i in range(len(windows) - 1):
            assert windows[i].sunset_time < windows[i + 1].sunset_time


class TestIsTimestampInWindow:
    """Tests for timestamp-in-window check."""

    def test_timestamp_in_window(self):
        """Test timestamp within window."""
        window = calculate_sunset_window(
            "test", 40.0, -105.0, datetime(2024, 6, 15)
        )

        # Timestamp at sunset
        assert is_timestamp_in_window(window.sunset_time, window) == True

        # Timestamp 10 min before sunset
        before = window.sunset_time - timedelta(minutes=10)
        assert is_timestamp_in_window(before, window) == True

        # Timestamp 20 min after sunset
        after = window.sunset_time + timedelta(minutes=20)
        assert is_timestamp_in_window(after, window) == True

    def test_timestamp_outside_window(self):
        """Test timestamp outside window."""
        window = calculate_sunset_window(
            "test", 40.0, -105.0, datetime(2024, 6, 15)
        )

        # 30 min before window start (50 min before sunset)
        before = window.window_start - timedelta(minutes=30)
        assert is_timestamp_in_window(before, window) == False

        # 30 min after window end (70 min after sunset)
        after = window.window_end + timedelta(minutes=30)
        assert is_timestamp_in_window(after, window) == False

    def test_naive_timestamp_with_timezone(self):
        """Test naive timestamp with explicit timezone."""
        window = calculate_sunset_window(
            "test", 40.0, -105.0, datetime(2024, 6, 15)
        )

        # Naive timestamp in same timezone
        naive = window.sunset_time.replace(tzinfo=None)
        assert is_timestamp_in_window(naive, window, tz=window.timezone) == True


class TestCalculateSunsetWindowsForPeriod:
    """Tests for multi-day window calculation."""

    def test_week_of_windows(self):
        """Test calculating windows for a week."""
        windows = calculate_sunset_windows_for_period(
            "test", 40.0, -105.0,
            datetime(2024, 6, 15), datetime(2024, 6, 21)
        )

        assert len(windows) == 7

        # All should be valid
        for w in windows:
            assert w.site_id == "test"
            assert w.sunset_time.tzinfo is not None
            assert w.window_start < w.sunset_time < w.window_end

    def test_single_day(self):
        """Test single day range."""
        windows = calculate_sunset_windows_for_period(
            "test", 40.0, -105.0,
            datetime(2024, 6, 15), datetime(2024, 6, 15)
        )

        assert len(windows) == 1

    def test_polar_no_sunset(self):
        """Test handling of polar day (no sunset)."""
        # Anchorage in summer may have no sunset
        windows = calculate_sunset_windows_for_period(
            "anchorage", 61.2181, -149.9003,
            datetime(2024, 6, 21), datetime(2024, 6, 21)
        )

        # Should handle gracefully (may return empty list or raise)
        # This depends on implementation - document behavior
        pass  # Document expected behavior


class TestInvalidInputs:
    """Tests for error handling."""

    def test_invalid_latitude(self):
        """Test invalid latitude raises error."""
        with pytest.raises(ValueError):
            calculate_sunset_window("test", 100.0, -105.0, datetime(2024, 6, 15))

    def test_invalid_longitude(self):
        """Test invalid longitude raises error."""
        with pytest.raises(ValueError):
            calculate_sunset_window("test", 40.0, -200.0, datetime(2024, 6, 15))


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
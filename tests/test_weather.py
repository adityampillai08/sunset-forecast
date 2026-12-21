"""Tests for weather forecast download and processing in src/sunset/weather.py."""

import pytest
from datetime import datetime
from pathlib import Path
from unittest.mock import Mock, patch, MagicMock
import numpy as np
import pandas as pd

from sunset.weather import (
    ForecastConfig,
    get_variable_name,
    HRRR_VARIABLES,
    GFS_VARIABLES,
    get_forecast_valid_time,
    get_features_path,
    extract_and_cache_features,
    load_cached_features,
)
from sunset.rays import RaySamplingConfig
from sunset.windows import SunsetWindow


class TestForecastConfig:
    """Tests for ForecastConfig dataclass."""

    def test_defaults(self):
        """Test default configuration values."""
        config = ForecastConfig(model="hrrr", lead_hours=10)
        assert config.model == "hrrr"
        assert config.lead_hours == 10
        assert config.variables == ["LCDC", "MCDC", "HCDC", "TCDC"]
        assert isinstance(config.grib_dir, Path)
        assert isinstance(config.features_dir, Path)
        assert config.keep_gribs == False
        assert isinstance(config.ray_config, RaySamplingConfig)

    def test_custom_config(self):
        """Test custom configuration."""
        config = ForecastConfig(
            model="gfs",
            lead_hours=36,
            variables=["TCDC", "RH"],
            grib_dir=Path("/custom/grib"),
            features_dir=Path("/custom/features"),
            keep_gribs=True,
        )
        assert config.model == "gfs"
        assert config.lead_hours == 36
        assert config.variables == ["TCDC", "RH"]
        assert config.grib_dir == Path("/custom/grib")
        assert config.features_dir == Path("/custom/features")
        assert config.keep_gribs == True


class TestGetVariableName:
    """Tests for variable name mapping."""

    def test_hrrr_variables(self):
        """Test HRRR variable name mapping."""
        assert get_variable_name("hrrr", "TCDC") == "TCDC:entire atmosphere"
        assert get_variable_name("hrrr", "LCDC") == "LCDC:low cloud layer"
        assert get_variable_name("hrrr", "MCDC") == "MCDC:middle cloud layer"
        assert get_variable_name("hrrr", "HCDC") == "HCDC:high cloud layer"
        assert get_variable_name("hrrr", "RH") == "RH:2 m above ground"
        assert get_variable_name("hrrr", "TMP") == "TMP:2 m above ground"

    def test_gfs_variables(self):
        """Test GFS variable name mapping."""
        assert get_variable_name("gfs", "TCDC") == "TCDC:entire atmosphere"
        assert get_variable_name("gfs", "LCDC") == "LCDC:low cloud layer"
        assert get_variable_name("gfs", "HCDC") == "HCDC:high cloud layer"

    def test_unknown_variable(self):
        """Test unknown variable returns as-is."""
        assert get_variable_name("hrrr", "UNKNOWN") == "UNKNOWN"
        assert get_variable_name("gfs", "UNKNOWN") == "UNKNOWN"
        assert get_variable_name("unknown_model", "TCDC") == "TCDC"


class TestGetForecastValidTime:
    """Tests for forecast valid time calculation."""

    def test_hrrr_valid_time(self):
        """Test HRRR valid time rounds to nearest hour."""
        from zoneinfo import ZoneInfo

        # Sunset at 20:15 MDT = 02:15 UTC next day
        sunset = datetime(2024, 6, 21, 20, 15, tzinfo=ZoneInfo("America/Denver"))
        valid = get_forecast_valid_time(sunset, lead_hours=10)

        # Should round to nearest hour
        assert valid.minute == 0
        assert valid.second == 0
        assert valid.tzinfo == ZoneInfo("UTC")
        # 02:15 UTC rounds to 02:00 UTC
        assert valid.hour == 2

    def test_hrrr_valid_time_rounding_up(self):
        """Test HRRR valid time rounds up when minute >= 30."""
        from zoneinfo import ZoneInfo

        # Sunset at 20:45 MDT = 02:45 UTC next day
        sunset = datetime(2024, 6, 21, 20, 45, tzinfo=ZoneInfo("America/Denver"))
        valid = get_forecast_valid_time(sunset, lead_hours=10)

        # 02:45 UTC rounds to 03:00 UTC
        assert valid.hour == 3

    def test_gfs_valid_time(self):
        """Test GFS valid time rounds to 6-hour boundary."""
        from zoneinfo import ZoneInfo

        sunset = datetime(2024, 6, 21, 20, 15, tzinfo=ZoneInfo("America/Denver"))
        valid = get_forecast_valid_time(sunset, lead_hours=36)

        assert valid.minute == 0
        assert valid.second == 0
        assert valid.hour % 6 == 0
        assert valid.tzinfo == ZoneInfo("UTC")

    def test_gfs_valid_time_midnight_rollover(self):
        """Test GFS valid time handles midnight rollover."""
        from zoneinfo import ZoneInfo

        # Sunset at 23:30 UTC (would round to 24:00 = next day 00:00)
        sunset = datetime(2024, 6, 21, 23, 30, tzinfo=ZoneInfo("UTC"))
        valid = get_forecast_valid_time(sunset, lead_hours=36)

        assert valid.hour == 0
        assert valid.day == 22  # Next day


class TestGetFeaturesPath:
    """Tests for feature cache path generation."""

    def test_path_generation(self):
        """Test cache path generation."""
        config = ForecastConfig(
            model="hrrr",
            lead_hours=10,
            features_dir=Path("/data/features"),
        )

        path = get_features_path(config, "grand-canyon", datetime(2024, 6, 21))

        expected = Path("/data/features/hrrr/lead10h/grand-canyon_2024-06-21.parquet")
        assert path == expected

    def test_gfs_path(self):
        """Test GFS cache path."""
        config = ForecastConfig(
            model="gfs",
            lead_hours=36,
            features_dir=Path("/data/features"),
        )

        path = get_features_path(config, "niwot-ridge", datetime(2024, 1, 15))

        expected = Path("/data/features/gfs/lead36h/niwot-ridge_2024-01-15.parquet")
        assert path == expected


class TestVariableMappings:
    """Tests for variable mapping dictionaries."""

    def test_hrrr_variables_complete(self):
        """Test HRRR variables has expected keys."""
        expected_keys = {"TCDC", "LCDC", "MCDC", "HCDC", "RH", "TMP", "PRATE", "VIS", "PWAT"}
        assert set(HRRR_VARIABLES.keys()) == expected_keys

    def test_gfs_variables_complete(self):
        """Test GFS variables has expected keys."""
        expected_keys = {"TCDC", "LCDC", "MCDC", "HCDC", "RH", "TMP", "PRATE", "VIS", "PWAT"}
        assert set(GFS_VARIABLES.keys()) == expected_keys

    def test_hrrr_values_not_empty(self):
        """Test HRRR variable values are not empty."""
        for key, value in HRRR_VARIABLES.items():
            assert value
            assert ":" in value  # GRIB format has colon

    def test_gfs_values_not_empty(self):
        """Test GFS variable values are not empty."""
        for key, value in GFS_VARIABLES.items():
            assert value
            assert ":" in value


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
"""Tests for ray sampling in src/sunset/rays.py."""

import pytest
import numpy as np
from datetime import datetime
from zoneinfo import ZoneInfo

from sunset.rays import (
    compute_ray_sample_points,
    compute_ray_sample_points_for_window,
    RaySamplingConfig,
    RaySamplePoint,
    DEFAULT_RAY_BEARINGS_OFFSET,
    DEFAULT_SAMPLE_DISTANCES_KM,
    DEFAULT_CLOUD_LAYERS,
    build_summary_features,
    get_forecast_valid_time,
)
from sunset.windows import SunsetWindow


class TestRaySamplingConfig:
    """Tests for RaySamplingConfig defaults."""

    def test_defaults(self):
        """Test default configuration values."""
        config = RaySamplingConfig()
        assert config.ray_bearing_offsets == DEFAULT_RAY_BEARINGS_OFFSET
        assert np.array_equal(config.sample_distances_km, DEFAULT_SAMPLE_DISTANCES_KM)
        assert config.cloud_layers == DEFAULT_CLOUD_LAYERS

    def test_custom_config(self):
        """Test custom configuration."""
        custom_offsets = [0, -10, 10]
        custom_distances = np.array([10, 50, 100])
        custom_layers = ["TCDC", "LCDC"]

        config = RaySamplingConfig(
            ray_bearing_offsets=custom_offsets,
            sample_distances_km=custom_distances,
            cloud_layers=custom_layers,
        )
        assert config.ray_bearing_offsets == custom_offsets
        assert np.array_equal(config.sample_distances_km, custom_distances)
        assert config.cloud_layers == custom_layers


class TestComputeRaySamplePoints:
    """Tests for ray sample point computation."""

    def test_basic_sampling(self):
        """Test basic ray sampling geometry."""
        lat, lon = 39.7392, -104.9903  # Denver
        sunset_az = 298.5  # Degrees

        points = compute_ray_sample_points(lat, lon, sunset_az)

        # 5 rays × 14 distances = 70 points
        assert len(points) == 70

        # Check ray indices
        ray_indices = {p.ray_index for p in points}
        assert ray_indices == {0, 1, 2, 3, 4}

        # Check distances
        distances = sorted({p.distance_km for p in points})
        assert distances == list(DEFAULT_SAMPLE_DISTANCES_KM)

    def test_ray_bearings(self):
        """Test that ray bearings are computed correctly."""
        lat, lon = 0.0, 0.0  # Equator for simple math
        sunset_az = 270.0  # Due west

        points = compute_ray_sample_points(lat, lon, sunset_az)

        # Check center ray (offset 0)
        center_points = [p for p in points if p.ray_index == 0]
        for p in center_points:
            assert abs(p.bearing - 270.0) < 0.01

        # Check -15° ray
        neg15_points = [p for p in points if p.ray_index == 1]
        for p in neg15_points:
            assert abs(p.bearing - 255.0) < 0.01

        # Check +15° ray
        pos15_points = [p for p in points if p.ray_index == 2]
        for p in pos15_points:
            assert abs(p.bearing - 285.0) < 0.01

        # Check -30° ray
        neg30_points = [p for p in points if p.ray_index == 3]
        for p in neg30_points:
            assert abs(p.bearing - 240.0) < 0.01

        # Check +30° ray
        pos30_points = [p for p in points if p.ray_index == 4]
        for p in pos30_points:
            assert abs(p.bearing - 300.0) < 0.01

    def test_bearing_wraparound(self):
        """Test bearing wraparound at 360°."""
        lat, lon = 39.7392, -104.9903
        sunset_az = 350.0  # Near north

        points = compute_ray_sample_points(lat, lon, sunset_az)

        # +30° should wrap to 20°
        pos30_points = [p for p in points if p.ray_index == 4]
        for p in pos30_points:
            assert abs(p.bearing - 20.0) < 0.01

        # -30° should be 320°
        neg30_points = [p for p in points if p.ray_index == 3]
        for p in neg30_points:
            assert abs(p.bearing - 320.0) < 0.01

    def test_destination_point_accuracy(self):
        """Test destination point calculation with known case.

        Along equator, moving west (270°) should only change longitude.
        """
        lat, lon = 0.0, 0.0
        sunset_az = 270.0  # Due west along equator

        points = compute_ray_sample_points(lat, lon, sunset_az)

        # Center ray at 50 km
        center_50 = [p for p in points if p.ray_index == 0 and p.distance_km == 50][0]

        # At equator, 1 degree ≈ 111 km
        # 50 km ≈ 0.45 degrees
        # Moving west decreases longitude
        assert abs(center_50.latitude - 0.0) < 0.001  # Latitude unchanged
        assert center_50.longitude < 0  # Longitude decreased
        assert abs(center_50.longitude - (-0.45)) < 0.05  # Approximate

    def test_northern_latitude(self):
        """Test at northern latitude (Denver)."""
        lat, lon = 39.7392, -104.9903
        sunset_az = 298.5

        points = compute_ray_sample_points(lat, lon, sunset_az)

        # Center ray (298.5°) and ±15° rays go northwest
        # ±30° rays: -30° = 268.5° (slightly south of west), +30° = 328.5° (northwest)
        for p in points:
            assert p.longitude < lon  # All go west
            # Center and +15, +30 rays go north
            if p.ray_index in [0, 2, 4]:
                assert p.latitude > lat
            # -30 ray (268.5°) goes slightly south
            if p.ray_index == 3:
                assert p.latitude < lat


class TestComputeRaySamplePointsForWindow:
    """Tests for computing points from SunsetWindow."""

    def test_from_window(self):
        """Test using SunsetWindow object."""
        from zoneinfo import ZoneInfo
        window = SunsetWindow(
            site_id="test",
            date=datetime(2024, 6, 21),
            sunset_time=datetime(2024, 6, 21, 20, 30, tzinfo=ZoneInfo("America/Denver")),
            sunset_azimuth=298.5,
            window_start=datetime(2024, 6, 21, 20, 10, tzinfo=ZoneInfo("America/Denver")),
            window_end=datetime(2024, 6, 21, 21, 10, tzinfo=ZoneInfo("America/Denver")),
            window_start_utc=datetime(2024, 6, 22, 2, 10, tzinfo=ZoneInfo("UTC")),
            window_end_utc=datetime(2024, 6, 22, 3, 10, tzinfo=ZoneInfo("UTC")),
            timezone="America/Denver",
        )

        points = compute_ray_sample_points_for_window(39.7392, -104.9903, window)

        assert len(points) == 70
        # All points should use the window's sunset azimuth
        for p in points:
            assert abs(p.bearing - (298.5 + p.bearing_offset) % 360) < 0.01


class TestBuildSummaryFeatures:
    """Tests for summary feature construction."""

    def test_basic_summary(self):
        """Test building summary features from ray values."""
        n_rays, n_distances, n_layers = 5, 14, 4
        ray_values = np.random.rand(n_rays, n_distances, n_layers)
        layer_names = ["LCDC", "MCDC", "HCDC", "TCDC"]
        distances = DEFAULT_SAMPLE_DISTANCES_KM

        features = build_summary_features(ray_values, layer_names, distances)

        # Should have features for each layer
        for layer in layer_names:
            # Global stats
            assert f"{layer}_mean_all" in features
            assert f"{layer}_std_all" in features
            assert f"{layer}_min_all" in features
            assert f"{layer}_max_all" in features

            # Center ray stats
            assert f"{layer}_center_mean" in features
            assert f"{layer}_center_min" in features
            assert f"{layer}_center_max" in features

            # Range stats
            assert f"{layer}_center_near_mean" in features
            assert f"{layer}_center_mid_mean" in features
            assert f"{layer}_center_far_mean" in features

            # Path clear
            assert f"{layer}_center_path_clear" in features

            # Gradient
            assert f"{layer}_center_grad_mean" in features
            assert f"{layer}_center_grad_max" in features

        # Cross-ray stats at each distance
        for dist in distances:
            for layer in layer_names:
                assert f"{layer}_crossray_dist{dist:.0f}_mean" in features
                assert f"{layer}_crossray_dist{dist:.0f}_std" in features
                assert f"{layer}_crossray_dist{dist:.0f}_range" in features

        # Interaction features
        assert "HCDC_clear_path_weighted" in features
        assert "HCDC_clear_path_mean" in features

    def test_with_nans(self):
        """Test summary features with NaN values."""
        n_rays, n_distances, n_layers = 5, 14, 4
        ray_values = np.full((n_rays, n_distances, n_layers), np.nan)
        # Fill some values
        ray_values[0, :, 0] = np.linspace(0, 1, n_distances)  # Center ray, layer 0
        ray_values[1, :, 0] = np.linspace(0.2, 0.8, n_distances)

        layer_names = ["LCDC", "MCDC", "HCDC", "TCDC"]
        distances = DEFAULT_SAMPLE_DISTANCES_KM

        features = build_summary_features(ray_values, layer_names, distances)

        # Should still compute stats for LCDC (layer 0)
        assert "LCDC_center_mean" in features
        assert not np.isnan(features["LCDC_center_mean"])
        # Other layers all NaN
        assert np.isnan(features["MCDC_center_mean"])


class TestGetForecastValidTime:
    """Tests for forecast valid time calculation."""

    def test_hrrr_valid_time(self):
        """Test HRRR valid time (hourly)."""
        from zoneinfo import ZoneInfo

        sunset = datetime(2024, 6, 21, 20, 15, tzinfo=ZoneInfo("America/Denver"))
        valid = get_forecast_valid_time(sunset, lead_hours=10)

        # Should be rounded to nearest hour in UTC
        # 20:15 MDT = 02:15 UTC next day
        # Rounded to 02:00 or 03:00 UTC
        assert valid.minute == 0
        assert valid.second == 0
        assert valid.tzinfo == ZoneInfo("UTC")

    def test_gfs_valid_time(self):
        """Test GFS valid time (6-hourly)."""
        from zoneinfo import ZoneInfo

        sunset = datetime(2024, 6, 21, 20, 15, tzinfo=ZoneInfo("America/Denver"))
        valid = get_forecast_valid_time(sunset, lead_hours=36)

        # Should be rounded to nearest 6-hour boundary in UTC
        assert valid.minute == 0
        assert valid.second == 0
        assert valid.hour % 6 == 0
        assert valid.tzinfo == ZoneInfo("UTC")


class TestRaySamplePoint:
    """Tests for RaySamplePoint dataclass."""

    def test_fields(self):
        """Test RaySamplePoint fields."""
        point = RaySamplePoint(
            ray_index=0,
            bearing_offset=0.0,
            distance_km=50.0,
            latitude=39.5,
            longitude=-105.5,
            bearing=298.5,
        )

        assert point.ray_index == 0
        assert point.bearing_offset == 0.0
        assert point.distance_km == 50.0
        assert point.latitude == 39.5
        assert point.longitude == -105.5
        assert point.bearing == 298.5


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
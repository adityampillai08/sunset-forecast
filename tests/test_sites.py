"""Tests for site metadata system in src/sunset/sites.py."""

import pytest
from datetime import date
from pathlib import Path
import pandas as pd

from sunset.sites import (
    SiteRecord,
    get_provisional_sites,
    validate_site_record,
    sites_to_dataframe,
    dataframe_to_sites,
    filter_us_sites,
    filter_by_duration,
    filter_by_interval,
    filter_by_camera_orientation,
    load_site_table,
    save_site_table,
    build_site_table,
)


class TestSiteRecord:
    """Tests for SiteRecord dataclass."""

    def test_basic_record(self):
        """Test creating a basic site record."""
        record = SiteRecord(
            site_id="test-site",
            site_name="Test Site",
            latitude=40.0,
            longitude=-105.0,
        )

        assert record.site_id == "test-site"
        assert record.site_name == "Test Site"
        assert record.latitude == 40.0
        assert record.longitude == -105.0
        assert record.verification_status == "unverified"
        assert record.camera_orientation_source == "unknown"

    def test_full_record(self):
        """Test creating a full site record."""
        record = SiteRecord(
            site_id="test-site",
            site_name="Test Site",
            latitude=40.0,
            longitude=-105.0,
            elevation_m=1500,
            timezone="America/Denver",
            country="US",
            camera_azimuth=270.0,
            camera_orientation_source="official_metadata",
            observation_start=date(2020, 1, 1),
            observation_end=date(2023, 12, 31),
            metadata_source="phenocam_api",
            verification_status="official",
            sky_fraction=0.5,
            image_interval_min=30,
            keep=True,
            sky_mask_region="top_half",
            notes="Test notes",
        )

        assert record.elevation_m == 1500
        assert record.camera_azimuth == 270.0
        assert record.observation_start == date(2020, 1, 1)
        assert record.verification_status == "official"

    def test_to_from_dict(self):
        """Test round-trip serialization."""
        record = SiteRecord(
            site_id="test-site",
            site_name="Test Site",
            latitude=40.0,
            longitude=-105.0,
            elevation_m=1500,
            timezone="America/Denver",
            camera_azimuth=270.0,
            camera_orientation_source="photo_estimated",
            observation_start=date(2020, 1, 1),
            observation_end=date(2023, 12, 31),
            metadata_source="phenocam_api",
            verification_status="verified",
            sky_fraction=0.5,
            image_interval_min=30,
        )

        d = record.to_dict()
        assert d["site_id"] == "test-site"
        assert d["camera_azimuth"] == 270.0
        assert d["observation_start"] == date(2020, 1, 1)

        restored = SiteRecord.from_dict(d)
        assert restored.site_id == record.site_id
        assert restored.latitude == record.latitude
        assert restored.camera_azimuth == record.camera_azimuth
        assert restored.observation_start == record.observation_start
        assert restored.verification_status == record.verification_status


class TestValidateSiteRecord:
    """Tests for validate_site_record function."""

    def test_valid_record(self):
        """Test validation of valid record."""
        record = SiteRecord(
            site_id="test", site_name="Test", latitude=40.0, longitude=-105.0
        )
        errors = validate_site_record(record)
        assert errors == []

    def test_invalid_latitude(self):
        """Test invalid latitude."""
        record = SiteRecord(
            site_id="test", site_name="Test", latitude=100.0, longitude=-105.0
        )
        errors = validate_site_record(record)
        assert any("latitude" in e.lower() for e in errors)

    def test_invalid_longitude(self):
        """Test invalid longitude."""
        record = SiteRecord(
            site_id="test", site_name="Test", latitude=40.0, longitude=200.0
        )
        errors = validate_site_record(record)
        assert any("longitude" in e.lower() for e in errors)

    def test_invalid_camera_azimuth(self):
        """Test invalid camera azimuth."""
        record = SiteRecord(
            site_id="test", site_name="Test", latitude=40.0, longitude=-105.0,
            camera_azimuth=400.0
        )
        errors = validate_site_record(record)
        assert any("camera_azimuth" in e.lower() for e in errors)

    def test_invalid_verification_status(self):
        """Test invalid verification status."""
        record = SiteRecord(
            site_id="test", site_name="Test", latitude=40.0, longitude=-105.0,
            verification_status="invalid"
        )
        errors = validate_site_record(record)
        assert any("verification_status" in e.lower() for e in errors)

    def test_invalid_orientation_source(self):
        """Test invalid orientation source."""
        record = SiteRecord(
            site_id="test", site_name="Test", latitude=40.0, longitude=-105.0,
            camera_orientation_source="invalid"
        )
        errors = validate_site_record(record)
        assert any("camera_orientation_source" in e.lower() for e in errors)


class TestGetProvisionalSites:
    """Tests for provisional sites."""

    def test_returns_eight_sites(self):
        """Test that 8 provisional sites are returned."""
        sites = get_provisional_sites()
        assert len(sites) == 8

    def test_all_have_required_fields(self):
        """Test all provisional sites have required fields."""
        sites = get_provisional_sites()
        for site in sites:
            assert site.site_id
            assert site.site_name
            assert -90 <= site.latitude <= 90
            assert -180 <= site.longitude <= 180
            assert site.camera_azimuth is not None
            assert 0 <= site.camera_azimuth <= 360
            assert site.verification_status == "manual"
            assert site.camera_orientation_source == "manual"

    def test_all_in_us_bounds(self):
        """Test all sites are in continental US."""
        sites = get_provisional_sites()
        for site in sites:
            assert 25 <= site.latitude <= 50
            assert -125 <= site.longitude <= -65
            assert site.country == "US"

    def test_all_in_sunset_azimuth_range(self):
        """Test all sites have camera azimuth in sunset range."""
        sites = get_provisional_sites()
        for site in sites:
            assert 240 <= site.camera_azimuth <= 300


class TestSitesDataFrameConversion:
    """Tests for DataFrame conversion."""

    def test_sites_to_dataframe(self):
        """Test converting sites to DataFrame."""
        sites = get_provisional_sites()
        df = sites_to_dataframe(sites)

        assert len(df) == 8
        assert "site_id" in df.columns
        assert "latitude" in df.columns
        assert "camera_azimuth" in df.columns
        assert "verification_status" in df.columns

    def test_dataframe_to_sites(self):
        """Test converting DataFrame to sites."""
        sites = get_provisional_sites()
        df = sites_to_dataframe(sites)
        restored = dataframe_to_sites(df)

        assert len(restored) == 8
        for orig, rest in zip(sites, restored):
            assert orig.site_id == rest.site_id
            assert orig.latitude == rest.latitude
            assert orig.camera_azimuth == rest.camera_azimuth


class TestFilterFunctions:
    """Tests for site filtering functions."""

    def test_filter_us_sites(self):
        """Test filtering for US sites."""
        sites = get_provisional_sites()
        df = sites_to_dataframe(sites)

        # Add a non-US site
        non_us = SiteRecord(
            site_id="non-us", site_name="Non-US", latitude=51.5, longitude=-0.1,
            country="UK", verification_status="manual"
        )
        df = pd.concat([df, pd.DataFrame([non_us.to_dict()])], ignore_index=True)

        filtered = filter_us_sites(df)
        assert len(filtered) == 8  # Only US sites
        assert all(f["country"] == "US" for _, f in filtered.iterrows())

    def test_filter_by_duration(self):
        """Test filtering by observation duration."""
        sites = get_provisional_sites()
        df = sites_to_dataframe(sites)

        # All provisional sites have 10+ years, so should pass 2-year filter
        filtered = filter_by_duration(df, min_years=2)
        assert len(filtered) == 8

        # With 20-year filter, some might fail
        filtered2 = filter_by_duration(df, min_years=20)
        assert len(filtered2) <= 8

    def test_filter_by_interval(self):
        """Test filtering by image interval."""
        sites = get_provisional_sites()
        df = sites_to_dataframe(sites)

        # All have 30 min interval
        filtered = filter_by_interval(df, max_interval_min=30)
        assert len(filtered) == 8

        filtered2 = filter_by_interval(df, max_interval_min=15)
        assert len(filtered2) == 0  # None have 15 min interval

    def test_filter_by_camera_orientation(self):
        """Test filtering by camera orientation."""
        sites = get_provisional_sites()
        df = sites_to_dataframe(sites)

        # All have azimuth 265-285, within default 240-300
        filtered = filter_by_camera_orientation(df)
        assert len(filtered) == 8

        # Tighter range
        filtered2 = filter_by_camera_orientation(df, azimuth_low=270, azimuth_high=280)
        assert len(filtered2) < 8  # Some outside this range

        # With require_verified=True, manual sites should be excluded
        filtered3 = filter_by_camera_orientation(df, require_verified=True)
        assert len(filtered3) == 0  # All are manual


class TestSiteTablePersistence:
    """Tests for saving/loading site tables."""

    def test_save_load_roundtrip(self, tmp_path):
        """Test saving and loading site table."""
        sites = get_provisional_sites()
        path = tmp_path / "sites.parquet"

        save_site_table(sites, path)
        assert path.exists()

        loaded = load_site_table(path)
        assert len(loaded) == 8

        for orig, load in zip(sites, loaded):
            assert orig.site_id == load.site_id
            assert orig.latitude == load.latitude
            assert orig.verification_status == load.verification_status

    def test_build_site_table(self, tmp_path):
        """Test building site table."""
        path = tmp_path / "sites.parquet"
        df = build_site_table(output_path=path, use_provisional=True, verify_online=False)

        assert len(df) == 8
        assert path.exists()
        assert "site_id" in df.columns


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
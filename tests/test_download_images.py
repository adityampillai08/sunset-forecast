"""Tests for image download pipeline in src/sunset/download_images.py."""

import pytest
from datetime import datetime, timedelta
from pathlib import Path
from unittest.mock import Mock, patch, MagicMock

from sunset.download_images import (
    ImageRecord,
    ImageManifest,
    LocalImageProvider,
    validate_image,
    download_image,
    download_images_for_window,
)
from sunset.windows import calculate_sunset_window, SunsetWindow, is_timestamp_in_window
from sunset.sun import get_timezone
from zoneinfo import ZoneInfo


class TestImageRecord:
    """Tests for ImageRecord dataclass."""

    def test_to_from_dict(self):
        """Test round-trip serialization."""
        record = ImageRecord(
            image_id="test_001",
            site_id="test-site",
            original_filename="test_2024-06-21_19-45-00.jpg",
            source_url="file:///data/test.jpg",
            source_provider="local",
            original_timestamp=datetime(2024, 6, 21, 19, 45),
            timestamp_timezone="America/Denver",
            timestamp_utc=datetime(2024, 6, 22, 1, 45, tzinfo=ZoneInfo("UTC")),
            sunset_time=datetime(2024, 6, 21, 20, 29, tzinfo=ZoneInfo("America/Denver")),
            sunset_azimuth=301.5,
            window_start=datetime(2024, 6, 21, 20, 9, tzinfo=ZoneInfo("America/Denver")),
            window_end=datetime(2024, 6, 21, 21, 9, tzinfo=ZoneInfo("America/Denver")),
        )

        d = record.to_dict()
        assert d["image_id"] == "test_001"
        assert d["site_id"] == "test-site"

        restored = ImageRecord.from_dict(d)
        assert restored.image_id == record.image_id
        assert restored.site_id == record.site_id
        assert restored.original_timestamp == record.original_timestamp
        assert restored.sunset_azimuth == record.sunset_azimuth


class TestLocalImageProvider:
    """Tests for LocalImageProvider."""

    def test_discover_images_no_directory(self, tmp_path):
        """Test discovering from non-existent directory."""
        provider = LocalImageProvider(tmp_path / "nonexistent")
        window = calculate_sunset_window("test", 40.0, -105.0, datetime(2024, 6, 15))

        images = provider.discover_images("test", 40.0, -105.0, window)
        assert images == []

    def test_discover_images_with_matching_files(self, tmp_path):
        """Test discovering images with matching timestamps."""
        site_dir = tmp_path / "test-site" / "2024-06-15"
        site_dir.mkdir(parents=True)

        # Create test image files
        (site_dir / "test_2024-06-15_20-20-00.jpg").write_bytes(b"fake")
        (site_dir / "test_2024-06-15_20-40-00.jpg").write_bytes(b"fake")
        (site_dir / "test_2024-06-15_12-00-00.jpg").write_bytes(b"fake")  # Outside window

        provider = LocalImageProvider(tmp_path)
        window = calculate_sunset_window("test-site", 40.0, -105.0, datetime(2024, 6, 15))

        images = provider.discover_images("test-site", 40.0, -105.0, window)

        # Should only find 2 images within window
        assert len(images) == 2
        assert all(is_timestamp_in_window(img.original_timestamp, window) for img in images)


class TestValidateImage:
    """Tests for validate_image function."""

    def test_validate_nonexistent(self, tmp_path):
        """Test validation of non-existent file."""
        result = validate_image(tmp_path / "nonexistent.jpg")
        assert result["valid"] == False
        assert "does not exist" in result["error"] or "cannot find" in result["error"].lower()

    def test_validate_empty_file(self, tmp_path):
        """Test validation of empty file."""
        empty_file = tmp_path / "empty.jpg"
        empty_file.write_bytes(b"")

        result = validate_image(empty_file)
        assert result["valid"] == False
        assert "empty" in result["error"].lower()

    def test_validate_valid_image(self, tmp_path):
        """Test validation of valid image."""
        from PIL import Image
        import numpy as np

        img_array = np.zeros((200, 300, 3), dtype=np.uint8)
        for i in range(300):
            img_array[:, i, :] = i % 255
        img = Image.fromarray(img_array)
        test_file = tmp_path / "valid.jpg"
        img.save(test_file)

        result = validate_image(test_file)
        assert result["valid"] == True
        assert result["width"] == 300
        assert result["height"] == 200
        assert result["file_size"] > 0
        assert len(result["sha256"]) == 64


class TestImageManifest:
    """Tests for ImageManifest."""

    def test_load_empty(self, tmp_path):
        """Test loading empty manifest."""
        manifest_path = tmp_path / "manifest.parquet"
        manifest = ImageManifest(manifest_path)
        df = manifest.load()

        assert len(df) == 0
        assert "image_id" in df.columns

    def test_add_records(self, tmp_path):
        """Test adding records to manifest."""
        manifest_path = tmp_path / "manifest.parquet"
        manifest = ImageManifest(manifest_path)
        manifest.load()

        records = [
            ImageRecord(
                image_id="test_001", site_id="test", original_filename="a.jpg",
                source_url="file:///a.jpg", source_provider="local",
                original_timestamp=datetime(2024, 6, 15, 20, 0),
                timestamp_timezone="America/Denver",
                timestamp_utc=datetime(2024, 6, 16, 2, 0, tzinfo=ZoneInfo("UTC")),
                sunset_time=datetime(2024, 6, 15, 20, 29, tzinfo=ZoneInfo("America/Denver")),
                sunset_azimuth=301.5,
                window_start=datetime(2024, 6, 15, 20, 9, tzinfo=ZoneInfo("America/Denver")),
                window_end=datetime(2024, 6, 15, 21, 9, tzinfo=ZoneInfo("America/Denver")),
            ),
            ImageRecord(
                image_id="test_002", site_id="test", original_filename="b.jpg",
                source_url="file:///b.jpg", source_provider="local",
                original_timestamp=datetime(2024, 6, 15, 20, 30),
                timestamp_timezone="America/Denver",
                timestamp_utc=datetime(2024, 6, 16, 2, 30, tzinfo=ZoneInfo("UTC")),
                sunset_time=datetime(2024, 6, 15, 20, 29, tzinfo=ZoneInfo("America/Denver")),
                sunset_azimuth=301.5,
                window_start=datetime(2024, 6, 15, 20, 9, tzinfo=ZoneInfo("America/Denver")),
                window_end=datetime(2024, 6, 15, 21, 9, tzinfo=ZoneInfo("America/Denver")),
            ),
        ]

        added = manifest.add_records(records)
        assert added == 2

        # Try adding duplicate
        added2 = manifest.add_records(records[:1])
        assert added2 == 0  # Duplicate should be skipped

        manifest.save()

        # Reload and verify
        manifest2 = ImageManifest(manifest_path)
        df = manifest2.load()
        assert len(df) == 2

    def test_update_record(self, tmp_path):
        """Test updating existing record."""
        manifest_path = tmp_path / "manifest.parquet"
        manifest = ImageManifest(manifest_path)
        manifest.load()

        record = ImageRecord(
            image_id="test_001", site_id="test", original_filename="a.jpg",
            source_url="file:///a.jpg", source_provider="local",
            original_timestamp=datetime(2024, 6, 15, 20, 0),
            timestamp_timezone="America/Denver",
            timestamp_utc=datetime(2024, 6, 16, 2, 0, tzinfo=ZoneInfo("UTC")),
            sunset_time=datetime(2024, 6, 15, 20, 29, tzinfo=ZoneInfo("America/Denver")),
            sunset_azimuth=301.5,
            window_start=datetime(2024, 6, 15, 20, 9, tzinfo=ZoneInfo("America/Denver")),
            window_end=datetime(2024, 6, 15, 21, 9, tzinfo=ZoneInfo("America/Denver")),
            download_status="pending",
        )

        manifest.add_records([record])

        # Update status
        record.download_status = "downloaded"
        record.local_path = Path("/data/test.jpg")
        record.validation_status = "valid"
        record.file_size_bytes = 1024
        record.image_width = 300
        record.image_height = 200
        record.sha256 = "abcd1234"
        updated = manifest.update_record(record)
        assert updated == True

        # Verify
        pending = manifest.get_pending_downloads()
        assert len(pending) == 0  # No longer pending

        valid = manifest.get_valid_images()
        assert len(valid) == 1  # Now valid
        assert valid[0].image_id == "test_001"

    def test_get_valid_images(self, tmp_path):
        """Test getting valid images."""
        manifest_path = tmp_path / "manifest.parquet"
        manifest = ImageManifest(manifest_path)
        manifest.load()

        record = ImageRecord(
            image_id="test_001", site_id="test", original_filename="a.jpg",
            source_url="file:///a.jpg", source_provider="local",
            original_timestamp=datetime(2024, 6, 15, 20, 0),
            timestamp_timezone="America/Denver",
            timestamp_utc=datetime(2024, 6, 16, 2, 0, tzinfo=ZoneInfo("UTC")),
            sunset_time=datetime(2024, 6, 15, 20, 29, tzinfo=ZoneInfo("America/Denver")),
            sunset_azimuth=301.5,
            window_start=datetime(2024, 6, 15, 20, 9, tzinfo=ZoneInfo("America/Denver")),
            window_end=datetime(2024, 6, 15, 21, 9, tzinfo=ZoneInfo("America/Denver")),
            download_status="downloaded",
            validation_status="valid",
            local_path=Path("/data/test.jpg"),
        )

        manifest.add_records([record])

        valid = manifest.get_valid_images()
        assert len(valid) == 1
        assert valid[0].image_id == "test_001"


class TestDownloadImagesForWindow:
    """Tests for download_images_for_window function."""

    def test_dry_run(self, tmp_path):
        """Test dry-run mode."""
        manifest_path = tmp_path / "manifest.parquet"
        manifest = ImageManifest(manifest_path)
        manifest.load()

        window = calculate_sunset_window("test", 40.0, -105.0, datetime(2024, 6, 15))
        output_dir = tmp_path / "downloaded"
        provider = LocalImageProvider(tmp_path / "raw")

        counts = download_images_for_window(
            "test", 40.0, -105.0, window, output_dir, manifest,
            provider=provider, max_images=5, dry_run=True
        )

        # Should have discovered 0 (no images exist)
        assert counts["discovered"] == 0
        assert counts["downloaded"] == 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
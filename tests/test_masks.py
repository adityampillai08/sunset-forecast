"""Tests for sky mask creation and management in src/sunset/masks.py."""

import pytest
import numpy as np
import cv2
from datetime import date, timedelta
from pathlib import Path
import json

from sunset.masks import (
    SkyMask,
    save_mask,
    load_mask,
    list_masks,
    get_mask_path,
    get_mask_metadata_path,
    apply_mask_to_image,
    get_sky_pixels,
)


class TestSkyMaskDataclass:
    """Tests for SkyMask dataclass."""

    def test_basic_creation(self, tmp_path):
        """Test basic SkyMask creation."""
        mask_path = tmp_path / "test_mask.png"
        mask = SkyMask(
            site_id="test-site",
            mask_path=mask_path,
            image_width=300,
            image_height=200,
            valid_from=date(2024, 1, 1),
            valid_to=date(2024, 12, 31),
            notes="Test mask",
        )

        assert mask.site_id == "test-site"
        assert mask.image_width == 300
        assert mask.image_height == 200
        assert mask.valid_from == date(2024, 1, 1)
        assert mask.valid_to == date(2024, 12, 31)
        assert mask.notes == "Test mask"

    def test_to_from_dict(self, tmp_path):
        """Test round-trip serialization."""
        mask_path = tmp_path / "test_mask.png"
        mask = SkyMask(
            site_id="test-site",
            mask_path=mask_path,
            image_width=300,
            image_height=200,
            valid_from=date(2024, 6, 15),
            valid_to=date(2025, 6, 15),
            notes="Test",
        )

        d = mask.to_dict()
        assert d["site_id"] == "test-site"
        assert d["image_width"] == 300
        assert d["valid_from"] == "2024-06-15"
        assert d["valid_to"] == "2025-06-15"

        restored = SkyMask.from_dict(d)
        assert restored.site_id == mask.site_id
        assert restored.image_width == mask.image_width
        assert restored.valid_from == mask.valid_from
        assert restored.valid_to == mask.valid_to

    def test_is_valid_for(self, tmp_path):
        """Test date range validity checking."""
        mask = SkyMask(
            site_id="test",
            mask_path=tmp_path / "mask.png",
            image_width=100,
            image_height=100,
            valid_from=date(2024, 1, 1),
            valid_to=date(2024, 12, 31),
        )

        assert mask.is_valid_for(date(2024, 6, 15)) == True
        assert mask.is_valid_for(date(2023, 12, 31)) == False
        assert mask.is_valid_for(date(2025, 1, 1)) == False
        assert mask.is_valid_for(date(2024, 1, 1)) == True  # Inclusive
        assert mask.is_valid_for(date(2024, 12, 31)) == True  # Inclusive


class TestSaveLoadMask:
    """Tests for saving and loading masks."""

    def test_save_and_load_mask(self, tmp_path):
        """Test saving and loading a mask."""
        mask_dir = tmp_path / "masks"
        mask_dir.mkdir()

        # Create a simple mask (half sky)
        mask_array = np.zeros((200, 300), dtype=bool)
        mask_array[:, 150:] = True  # Right half is sky

        sky_mask = save_mask(
            site_id="test-site",
            mask=mask_array,
            image_width=300,
            image_height=200,
            mask_dir=mask_dir,
            valid_from=date(2024, 1, 1),
            valid_to=date(2024, 12, 31),
            notes="Test mask",
        )

        # Check files exist
        assert (mask_dir / "test-site_sky_mask.png").exists()
        assert (mask_dir / "test-site_sky_mask.json").exists()

        # Load and verify
        loaded = load_mask("test-site", mask_dir)
        assert loaded is not None
        assert loaded.site_id == "test-site"
        assert loaded.image_width == 300
        assert loaded.image_height == 200
        assert loaded.valid_from == date(2024, 1, 1)
        assert loaded.valid_to == date(2024, 12, 31)

        # Verify mask content
        loaded_array = loaded.load_mask()
        assert loaded_array.shape == (200, 300)
        assert np.array_equal(loaded_array, mask_array)

        # Check sky fraction
        assert abs(sky_mask.sky_fraction() - 0.5) < 0.01
        assert abs(loaded.sky_fraction() - 0.5) < 0.01

    def test_load_nonexistent(self, tmp_path):
        """Test loading non-existent mask returns None."""
        result = load_mask("nonexistent", tmp_path)
        assert result is None

    def test_list_masks(self, tmp_path):
        """Test listing multiple masks."""
        mask_dir = tmp_path / "masks"
        mask_dir.mkdir()

        # Create two masks
        for site_id in ["site1", "site2"]:
            mask_array = np.ones((100, 100), dtype=bool)
            save_mask(site_id, mask_array, 100, 100, mask_dir=mask_dir)

        masks = list_masks(mask_dir)
        assert len(masks) == 2
        site_ids = {m.site_id for m in masks}
        assert site_ids == {"site1", "site2"}

    def test_mask_path_functions(self):
        """Test path helper functions."""
        mask_dir = Path("/data/masks")
        assert get_mask_path("test", mask_dir) == mask_dir / "test_sky_mask.png"
        assert get_mask_metadata_path("test", mask_dir) == mask_dir / "test_sky_mask.json"


class TestMaskApplication:
    """Tests for applying masks to images."""

    def test_apply_mask_to_image(self, tmp_path):
        """Test applying mask to an image."""
        mask_dir = tmp_path / "masks"
        mask_dir.mkdir()

        # Create mask: top half is sky
        mask_array = np.zeros((200, 300), dtype=bool)
        mask_array[:100, :] = True

        save_mask("test-site", mask_array, 300, 200, mask_dir=mask_dir)

        # Create test image
        img = np.zeros((200, 300, 3), dtype=np.uint8)
        img[:] = (100, 150, 200)  # BGR color
        img_path = tmp_path / "test.jpg"
        cv2.imwrite(str(img_path), img)

        # Apply mask
        masked = apply_mask_to_image(img_path, "test-site", mask_dir=mask_dir)

        # Top half should retain color (approximately), bottom half should be black
        assert np.allclose(masked[50, 150], [100, 150, 200], atol=2)  # Sky region
        assert np.array_equal(masked[150, 150], [0, 0, 0])  # Non-sky region

    def test_apply_mask_with_output(self, tmp_path):
        """Test applying mask and saving to output path."""
        mask_dir = tmp_path / "masks"
        mask_dir.mkdir()

        mask_array = np.ones((100, 100), dtype=bool)
        save_mask("test-site", mask_array, 100, 100, mask_dir=mask_dir)

        img = np.full((100, 100, 3), (50, 100, 150), dtype=np.uint8)
        img_path = tmp_path / "test.jpg"
        cv2.imwrite(str(img_path), img)

        output_path = tmp_path / "masked.jpg"
        masked = apply_mask_to_image(img_path, "test-site", output_path=output_path, mask_dir=mask_dir)

        assert output_path.exists()
        saved = cv2.imread(str(output_path))
        assert np.array_equal(saved, masked)

    def test_get_sky_pixels(self, tmp_path):
        """Test extracting sky pixels from an image."""
        mask_dir = tmp_path / "masks"
        mask_dir.mkdir()

        # Mask: left half is sky
        mask_array = np.zeros((100, 100), dtype=bool)
        mask_array[:, :50] = True

        save_mask("test-site", mask_array, 100, 100, mask_dir=mask_dir)

        # Create test image with gradient
        img = np.zeros((100, 100, 3), dtype=np.uint8)
        for i in range(100):
            img[:, i] = (i * 2, i * 2, i * 2)
        img_path = tmp_path / "test.jpg"
        cv2.imwrite(str(img_path), img)

        sky_pixels = get_sky_pixels(img_path, "test-site", mask_dir=mask_dir)

        # Should have 100 * 50 = 5000 sky pixels
        assert sky_pixels.shape == (5000, 3)

        # All sky pixels should be from left half (lower values)
        assert np.max(sky_pixels) < 100  # Left half has values < 100


class TestMaskResize:
    """Tests for mask resizing when image dimensions differ."""

    def test_apply_mask_resizes_mask(self, tmp_path):
        """Test that mask is resized to match image."""
        mask_dir = tmp_path / "masks"
        mask_dir.mkdir()

        # Create mask for 100x100
        mask_array = np.zeros((100, 100), dtype=bool)
        mask_array[:50, :] = True  # Top half
        save_mask("test-site", mask_array, 100, 100, mask_dir=mask_dir)

        # Create larger image (200x200)
        img = np.full((200, 200, 3), (100, 100, 100), dtype=np.uint8)
        img_path = tmp_path / "large.jpg"
        cv2.imwrite(str(img_path), img)

        # Apply mask - should resize mask to 200x200
        masked = apply_mask_to_image(img_path, "test-site", mask_dir=mask_dir)

        # Top 100 rows should be sky (retain color), bottom 100 should be black
        assert np.array_equal(masked[50, 100], [100, 100, 100])
        assert np.array_equal(masked[150, 100], [0, 0, 0])

    def test_get_sky_pixels_resizes_mask(self, tmp_path):
        """Test that get_sky_pixels resizes mask."""
        mask_dir = tmp_path / "masks"
        mask_dir.mkdir()

        mask_array = np.zeros((50, 50), dtype=bool)
        mask_array[:, :25] = True
        save_mask("test-site", mask_array, 50, 50, mask_dir=mask_dir)

        # Larger image
        img = np.full((100, 100, 3), (200, 200, 200), dtype=np.uint8)
        img_path = tmp_path / "large.jpg"
        cv2.imwrite(str(img_path), img)

        sky_pixels = get_sky_pixels(img_path, "test-site", mask_dir=mask_dir)

        # Should have 100 * 50 = 5000 pixels (mask resized to 100x100, left half = 50 cols)
        assert sky_pixels.shape == (5000, 3)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
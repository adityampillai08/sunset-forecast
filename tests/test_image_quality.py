"""Tests for image quality filtering in src/sunset/image_quality.py."""

import pytest
from pathlib import Path
import numpy as np
from PIL import Image

from sunset.image_quality import (
    check_image_quality,
    check_duplicate_images,
    filter_images_by_quality,
    DEFAULT_MIN_DIMENSION,
    DEFAULT_MIN_FILE_SIZE,
    DEFAULT_MIN_MEAN_BRIGHTNESS,
    DEFAULT_MAX_MEAN_BRIGHTNESS,
    DEFAULT_MIN_STD_BRIGHTNESS,
)


class MockImageRecord:
    """Mock image record for testing filter_images_by_quality."""
    def __init__(self, local_path: Path):
        self.local_path = local_path


class TestCheckImageQuality:
    """Tests for check_image_quality function."""

    def test_nonexistent_file(self, tmp_path):
        """Test non-existent file."""
        result = check_image_quality(tmp_path / "nonexistent.jpg")
        assert result.valid == False
        assert len(result.rejection_reasons) > 0

    def test_empty_file(self, tmp_path):
        """Test empty file."""
        empty_file = tmp_path / "empty.jpg"
        empty_file.write_bytes(b"")

        result = check_image_quality(empty_file)
        assert result.valid == False
        assert any("empty" in r.lower() for r in result.rejection_reasons)

    def test_valid_image(self, tmp_path):
        """Test valid image with gradient to ensure variation."""
        # Create image with gradient to ensure variation (std > 2.0)
        img_array = np.zeros((200, 300, 3), dtype=np.uint8)
        for i in range(300):
            img_array[:, i, :] = i % 255
        img = Image.fromarray(img_array)
        test_file = tmp_path / "valid.jpg"
        img.save(test_file)

        result = check_image_quality(test_file)
        assert result.valid == True
        assert result.image_width == 300
        assert result.image_height == 200
        assert result.file_size_bytes > 0
        assert len(result.sha256) == 64
        assert result.scores["mean_brightness"] > 0
        assert result.scores["std_brightness"] > 2.0  # Must pass contrast check

    def test_too_small_image(self, tmp_path):
        """Test image below minimum dimension."""
        img_array = np.random.randint(0, 255, (50, 50, 3), dtype=np.uint8)
        img = Image.fromarray(img_array)
        test_file = tmp_path / "small.jpg"
        img.save(test_file)

        result = check_image_quality(test_file)
        assert result.valid == False
        assert any("too small" in r.lower() for r in result.rejection_reasons)

    def test_blank_image(self, tmp_path):
        """Test uniform/blank image."""
        img_array = np.full((200, 300, 3), 128, dtype=np.uint8)
        img = Image.fromarray(img_array)
        test_file = tmp_path / "blank.jpg"
        img.save(test_file)

        result = check_image_quality(test_file)
        assert result.valid == False
        assert any("contrast" in r.lower() or "blank" in r.lower() for r in result.rejection_reasons)

    def test_all_black_image(self, tmp_path):
        """Test completely black image."""
        img_array = np.zeros((200, 300, 3), dtype=np.uint8)
        img = Image.fromarray(img_array)
        test_file = tmp_path / "black.jpg"
        img.save(test_file)

        result = check_image_quality(test_file)
        assert result.valid == False
        assert any("dark" in r.lower() for r in result.rejection_reasons)

    def test_all_white_image(self, tmp_path):
        """Test completely white image."""
        img_array = np.full((200, 300, 3), 255, dtype=np.uint8)
        img = Image.fromarray(img_array)
        test_file = tmp_path / "white.jpg"
        img.save(test_file)

        result = check_image_quality(test_file)
        assert result.valid == False
        assert any("bright" in r.lower() for r in result.rejection_reasons)

    def test_custom_thresholds(self, tmp_path):
        """Test with custom thresholds."""
        # Image with gradient (std > 2.0) and mean brightness ~127
        img_array = np.zeros((200, 300, 3), dtype=np.uint8)
        for i in range(300):
            img_array[:, i, :] = i % 255
        img = Image.fromarray(img_array)
        test_file = tmp_path / "gradient.jpg"
        img.save(test_file)

        # Default thresholds should pass
        result = check_image_quality(test_file)
        assert result.valid == True

        # But if we set threshold to 200, should fail (mean is ~127)
        result2 = check_image_quality(test_file, min_mean_brightness=200.0)
        assert result2.valid == False
        assert any("dark" in r.lower() for r in result2.rejection_reasons)


class TestCheckDuplicateImages:
    """Tests for duplicate image detection."""

    def test_same_file_not_duplicate(self, tmp_path):
        """Test that same file is detected as duplicate."""
        img_array = np.random.randint(0, 255, (200, 300, 3), dtype=np.uint8)
        img = Image.fromarray(img_array)
        test_file = tmp_path / "test.jpg"
        img.save(test_file)

        # First check - should not be duplicate
        is_dup, file_hash = check_duplicate_images(test_file, set())
        assert is_dup == False
        assert len(file_hash) == 64  # SHA256

        # Second check with same hash - should be duplicate
        is_dup2, _ = check_duplicate_images(test_file, {file_hash})
        assert is_dup2 == True

    def test_different_files_not_duplicate(self, tmp_path):
        """Test that different files are not duplicates."""
        img1 = np.random.randint(0, 255, (200, 300, 3), dtype=np.uint8)
        img2 = np.random.randint(0, 255, (200, 300, 3), dtype=np.uint8)

        file1 = tmp_path / "test1.jpg"
        file2 = tmp_path / "test2.jpg"
        Image.fromarray(img1).save(file1)
        Image.fromarray(img2).save(file2)

        is_dup1, hash1 = check_duplicate_images(file1, set())
        is_dup2, hash2 = check_duplicate_images(file2, {hash1})

        assert is_dup1 == False
        assert is_dup2 == False
        assert hash1 != hash2


class TestFilterImagesByQuality:
    """Tests for filter_images_by_quality function."""

    def test_filter_mixed_valid_invalid(self, tmp_path):
        """Test filtering a mix of valid and invalid images."""
        # Create test images
        valid_img = np.zeros((200, 300, 3), dtype=np.uint8)
        for i in range(300):
            valid_img[:, i, :] = i % 255

        invalid_small = np.random.randint(0, 255, (50, 50, 3), dtype=np.uint8)
        invalid_blank = np.full((200, 300, 3), 128, dtype=np.uint8)

        valid_file = tmp_path / "valid.jpg"
        small_file = tmp_path / "small.jpg"
        blank_file = tmp_path / "blank.jpg"

        Image.fromarray(valid_img).save(valid_file)
        Image.fromarray(invalid_small).save(small_file)
        Image.fromarray(invalid_blank).save(blank_file)

        records = [
            MockImageRecord(valid_file),
            MockImageRecord(small_file),
            MockImageRecord(blank_file),
            MockImageRecord(tmp_path / "nonexistent.jpg"),
        ]

        valid, rejected = filter_images_by_quality(records)

        assert len(valid) == 1
        assert len(rejected) == 3
        assert valid[0].local_path == valid_file

    def test_duplicate_detection_in_filter(self, tmp_path):
        """Test duplicate detection during filtering."""
        img_array = np.random.randint(0, 255, (200, 300, 3), dtype=np.uint8)
        test_file = tmp_path / "test.jpg"
        Image.fromarray(img_array).save(test_file)

        records = [
            MockImageRecord(test_file),
            MockImageRecord(test_file),  # Same file twice
        ]

        valid, rejected = filter_images_by_quality(records, check_duplicates=True)

        assert len(valid) == 1
        assert len(rejected) == 1
        assert any("duplicate" in r[1].lower() for r in rejected)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
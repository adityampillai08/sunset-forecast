"""Tests for pixel-based sunset features in src/sunset/pixel_features.py."""

import pytest
import numpy as np
import cv2
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from sunset.pixel_features import (
    PixelFeatureRecord,
    compute_sha256,
    load_image_rgb,
    rgb_to_hsv_vectorized,
    extract_pixel_features,
    compute_pixel_score,
    HUE_RED_1_MAX,
    HUE_RED_2_MIN,
    HUE_RED_2_MAX,
    HUE_ORANGE_MIN,
    HUE_ORANGE_MAX,
    HUE_YELLOW_MIN,
    HUE_YELLOW_MAX,
    SATURATION_THRESHOLD,
    VALUE_CLIP_THRESHOLD,
)


class TestPixelFeatureRecord:
    """Tests for PixelFeatureRecord dataclass."""

    def test_default_creation(self):
        """Test creating a record with defaults."""
        record = PixelFeatureRecord(
            image_id="test_001",
            site_id="test",
            original_timestamp=datetime(2024, 6, 21, 20, 30, tzinfo=ZoneInfo("UTC")),
            original_filename="test.jpg",
            local_path="/path/test.jpg",
        )
        assert record.image_id == "test_001"
        assert record.site_id == "test"
        assert record.sky_pixel_count == 0
        assert record.warm_pixel_proportion == 0.0
        assert record.sha256 == ""

    def test_to_dict(self):
        """Test conversion to dictionary."""
        record = PixelFeatureRecord(
            image_id="test_001",
            site_id="test",
            original_timestamp=datetime(2024, 6, 21, 20, 30, tzinfo=ZoneInfo("UTC")),
            original_filename="test.jpg",
            local_path="/path/test.jpg",
            warm_pixel_proportion=0.25,
        )
        d = record.to_dict()
        assert d['image_id'] == "test_001"
        assert d['warm_pixel_proportion'] == 0.25

    def test_from_dict(self):
        """Test creation from dictionary."""
        d = {
            'image_id': 'test_001',
            'site_id': 'test',
            'original_timestamp': datetime(2024, 6, 21, 20, 30, tzinfo=ZoneInfo("UTC")),
            'original_filename': 'test.jpg',
            'local_path': '/path/test.jpg',
            'warm_pixel_proportion': 0.25,
        }
        record = PixelFeatureRecord.from_dict(d)
        assert record.image_id == "test_001"
        assert record.warm_pixel_proportion == 0.25


class TestSHA256:
    """Tests for SHA256 computation."""

    def test_compute_sha256(self, tmp_path):
        """Test SHA256 computation on a file."""
        test_file = tmp_path / "test.jpg"
        test_file.write_bytes(b"test content")

        sha = compute_sha256(test_file)
        assert len(sha) == 64  # SHA256 hex length
        assert all(c in '0123456789abcdef' for c in sha)


class TestImageLoading:
    """Tests for image loading."""

    def test_load_valid_image(self, tmp_path):
        """Test loading a valid image."""
        # Create a synthetic test image - use PNG to avoid JPEG compression artifacts
        img = np.zeros((100, 100, 3), dtype=np.uint8)
        img[:, :] = (100, 150, 200)  # BGR
        test_file = tmp_path / "test.png"
        cv2.imwrite(str(test_file), img)

        rgb = load_image_rgb(test_file)
        assert rgb is not None
        assert rgb.shape == (100, 100, 3)
        # Should be RGB now - allow small tolerance for compression
        assert abs(int(rgb[0, 0, 0]) - 200) <= 2  # R
        assert abs(int(rgb[0, 0, 1]) - 150) <= 2  # G
        assert abs(int(rgb[0, 0, 2]) - 100) <= 2  # B

    def test_load_nonexistent_image(self):
        """Test loading a nonexistent image."""
        rgb = load_image_rgb(Path("/nonexistent/path.jpg"))
        assert rgb is None


class TestRGBToHSV:
    """Tests for RGB to HSV conversion."""

    def test_red_to_hsv(self):
        """Test red color converts to correct HSV."""
        # Red in RGB
        rgb = np.array([[[255, 0, 0]]], dtype=np.uint8)  # Shape (1, 1, 3)
        hsv = rgb_to_hsv_vectorized(rgb)
        # OpenCV: Red is H=0
        assert hsv[0, 0] == 0
        assert hsv[0, 1] == 255  # Full saturation
        assert hsv[0, 2] == 255  # Full value

    def test_green_to_hsv(self):
        """Test green color converts to correct HSV."""
        rgb = np.array([[[0, 255, 0]]], dtype=np.uint8)
        hsv = rgb_to_hsv_vectorized(rgb)
        # OpenCV: Green is H=60
        assert hsv[0, 0] == 60

    def test_blue_to_hsv(self):
        """Test blue color converts to correct HSV."""
        rgb = np.array([[[0, 0, 255]]], dtype=np.uint8)
        hsv = rgb_to_hsv_vectorized(rgb)
        # OpenCV: Blue is H=120
        assert hsv[0, 0] == 120

    def test_gray_to_hsv(self):
        """Test gray color converts to HSV with zero saturation."""
        rgb = np.array([[[128, 128, 128]]], dtype=np.uint8)
        hsv = rgb_to_hsv_vectorized(rgb)
        assert hsv[0, 1] == 0  # Zero saturation

    def test_batch_conversion(self):
        """Test batch conversion of multiple pixels."""
        rgb = np.array([
            [255, 0, 0],    # Red
            [0, 255, 0],    # Green
            [0, 0, 255],    # Blue
            [128, 128, 128], # Gray
        ], dtype=np.uint8)
        hsv = rgb_to_hsv_vectorized(rgb)
        assert hsv.shape == (4, 3)
        assert hsv[0, 0] == 0    # Red
        assert hsv[1, 0] == 60   # Green
        assert hsv[2, 0] == 120  # Blue
        assert hsv[3, 1] == 0    # Gray has zero saturation


class TestHSVThresholds:
    """Tests for HSV threshold constants."""

    def test_threshold_values(self):
        """Verify HSV threshold constants."""
        # OpenCV uses H: 0-179, S: 0-255, V: 0-255
        assert HUE_RED_1_MAX == 15
        assert HUE_RED_2_MIN == 75
        assert HUE_RED_2_MAX == 90
        assert HUE_ORANGE_MIN == 5
        assert HUE_ORANGE_MAX == 15
        assert HUE_YELLOW_MIN == 15
        assert HUE_YELLOW_MAX == 35
        assert SATURATION_THRESHOLD == 76  # ~0.3 * 255
        assert VALUE_CLIP_THRESHOLD == 242  # ~0.95 * 255


class TestExtractPixelFeatures:
    """Tests for extract_pixel_features function."""

    def create_test_image(self, tmp_path, color=(100, 150, 200), size=(200, 300)):
        """Create a test image with uniform color."""
        img = np.zeros((size[0], size[1], 3), dtype=np.uint8)
        img[:, :] = color  # BGR
        test_file = tmp_path / "test.jpg"
        cv2.imwrite(str(test_file), img)
        return test_file

    def create_gradient_image(self, tmp_path, size=(200, 300)):
        """Create a test image with horizontal gradient."""
        img = np.zeros((size[0], size[1], 3), dtype=np.uint8)
        for x in range(size[1]):
            val = int(255 * x / size[1])
            img[:, x] = (val, val // 2, 255 - val)  # BGR gradient
        test_file = tmp_path / "gradient.jpg"
        cv2.imwrite(str(test_file), img)
        return test_file

    def create_sunset_like_image(self, tmp_path, size=(200, 300)):
        """Create a test image resembling a sunset (warm colors at bottom)."""
        img = np.zeros((size[0], size[1], 3), dtype=np.uint8)
        for y in range(size[0]):
            # Top: blue sky
            # Bottom: orange/red horizon
            ratio = y / size[0]
            if ratio < 0.5:
                # Blue sky
                b = int(200 * (1 - ratio * 2))
                g = int(100 * (1 - ratio * 2))
                r = int(50 * (1 - ratio * 2))
            else:
                # Warm horizon
                r = int(255 * (ratio - 0.5) * 2)
                g = int(150 * (ratio - 0.5) * 2)
                b = int(50 * (1 - (ratio - 0.5) * 2))
            img[y, :] = (b, g, r)
        test_file = tmp_path / "sunset.jpg"
        cv2.imwrite(str(test_file), img)
        return test_file

    def test_extract_features_uniform_image(self, tmp_path):
        """Test feature extraction on uniform color image."""
        test_file = self.create_test_image(tmp_path, color=(100, 150, 200))

        # Create a full mask (all sky) using a mock mask object
        from sunset.masks import SkyMask
        mask = SkyMask(
            site_id="test",
            mask_path=Path("data/masks/test_sky_mask.png"),
            image_width=300,
            image_height=200,
        )
        # Override load_mask to return full sky mask
        mask.load_mask = lambda: np.ones((200, 300), dtype=bool)

        rec = extract_pixel_features(
            image_path=test_file,
            site_id="test",
            image_id="test_001",
            original_timestamp=datetime(2024, 6, 21, 20, 30, tzinfo=ZoneInfo("America/Denver")),
            original_filename="test.jpg",
            mask=mask,
        )

        assert rec.image_id == "test_001"
        assert rec.sky_pixel_count == 300 * 200
        assert rec.sky_fraction == 1.0
        assert not rec.image_corrupted
        assert not rec.mask_missing
        assert not rec.insufficient_sky_pixels
        assert rec.sha256 != ""
        # Uniform color should have zero std
        assert rec.rgb_std_r == 0.0
        assert rec.rgb_std_g == 0.0
        assert rec.rgb_std_b == 0.0

    def test_extract_features_gradient_image(self, tmp_path):
        """Test feature extraction on gradient image."""
        test_file = self.create_gradient_image(tmp_path)

        from sunset.masks import SkyMask
        mask = SkyMask(
            site_id="test",
            mask_path=Path("data/masks/test_sky_mask.png"),
            image_width=300,
            image_height=200,
        )
        mask.load_mask = lambda: np.ones((200, 300), dtype=bool)

        rec = extract_pixel_features(
            image_path=test_file,
            site_id="test",
            image_id="test_002",
            original_timestamp=datetime(2024, 6, 21, 20, 30, tzinfo=ZoneInfo("America/Denver")),
            original_filename="gradient.jpg",
            mask=mask,
        )

        assert rec.sky_pixel_count == 300 * 200
        # Gradient should have non-zero std
        assert rec.rgb_std_r > 0
        assert rec.rgb_std_g > 0
        assert rec.rgb_std_b > 0
        # Should have some horizontal gradient
        assert rec.horizontal_hue_gradient >= 0

    def test_extract_features_sunset_like_image(self, tmp_path):
        """Test feature extraction on sunset-like image."""
        test_file = self.create_sunset_like_image(tmp_path)

        from sunset.masks import SkyMask
        mask = SkyMask(
            site_id="test",
            mask_path=Path("data/masks/test_sky_mask.png"),
            image_width=300,
            image_height=200,
        )
        mask.load_mask = lambda: np.ones((200, 300), dtype=bool)

        rec = extract_pixel_features(
            image_path=test_file,
            site_id="test",
            image_id="test_003",
            original_timestamp=datetime(2024, 6, 21, 20, 30, tzinfo=ZoneInfo("America/Denver")),
            original_filename="sunset.jpg",
            mask=mask,
        )

        # Should detect warm colors in lower portion
        assert rec.warm_pixel_proportion > 0
        # Horizon band should have warm colors
        assert rec.horizon_warm_proportion >= rec.warm_pixel_proportion  # At least as much
        # Vertical gradient should be strong
        assert rec.vertical_hue_gradient > 0

    def test_extract_features_with_partial_mask(self, tmp_path):
        """Test feature extraction with partial sky mask."""
        test_file = self.create_gradient_image(tmp_path)

        # Create mask with only top half as sky
        mask_array = np.zeros((200, 300), dtype=bool)
        mask_array[:100, :] = True  # Top half

        from sunset.masks import SkyMask
        mask = SkyMask(
            site_id="test",
            mask_path=Path("data/masks/test_sky_mask.png"),
            image_width=300,
            image_height=200,
        )
        # Override load_mask to return our custom mask
        original_load = mask.load_mask
        mask.load_mask = lambda: mask_array

        rec = extract_pixel_features(
            image_path=test_file,
            site_id="test",
            image_id="test_004",
            original_timestamp=datetime(2024, 6, 21, 20, 30, tzinfo=ZoneInfo("America/Denver")),
            original_filename="gradient.jpg",
            mask=mask,
        )

        assert rec.sky_pixel_count == 100 * 300
        assert rec.sky_fraction == 0.5

    def test_extract_features_missing_mask_fallback(self, tmp_path):
        """Test feature extraction falls back to full image when mask missing."""
        test_file = self.create_test_image(tmp_path)

        rec = extract_pixel_features(
            image_path=test_file,
            site_id="test",
            image_id="test_005",
            original_timestamp=datetime(2024, 6, 21, 20, 30, tzinfo=ZoneInfo("America/Denver")),
            original_filename="test.jpg",
            mask=None,  # No mask provided
        )

        assert rec.mask_missing
        assert rec.sky_pixel_count == 300 * 200  # Full image used

    def test_extract_features_corrupted_image(self, tmp_path):
        """Test feature extraction handles corrupted image."""
        test_file = tmp_path / "corrupt.jpg"
        test_file.write_bytes(b"not an image")

        rec = extract_pixel_features(
            image_path=test_file,
            site_id="test",
            image_id="test_006",
            original_timestamp=datetime(2024, 6, 21, 20, 30, tzinfo=ZoneInfo("America/Denver")),
            original_filename="corrupt.jpg",
        )

        assert rec.image_corrupted
        assert rec.sky_pixel_count == 0

    def test_insufficient_sky_pixels(self, tmp_path):
        """Test handling of images with very few sky pixels."""
        test_file = self.create_test_image(tmp_path)

        # Create mask with only 10 sky pixels
        mask_array = np.zeros((200, 300), dtype=bool)
        mask_array[0, 0] = True
        mask_array[0, 1] = True

        from sunset.masks import SkyMask
        mask = SkyMask(
            site_id="test",
            mask_path=Path("data/masks/test_sky_mask.png"),
            image_width=300,
            image_height=200,
        )
        mask.load_mask = lambda: mask_array

        rec = extract_pixel_features(
            image_path=test_file,
            site_id="test",
            image_id="test_007",
            original_timestamp=datetime(2024, 6, 21, 20, 30, tzinfo=ZoneInfo("America/Denver")),
            original_filename="test.jpg",
            mask=mask,
        )

        assert rec.insufficient_sky_pixels
        assert rec.sky_pixel_count == 2


class TestComputePixelScore:
    """Tests for compute_pixel_score function."""

    def test_score_range(self):
        """Test that score is always in [0, 1]."""
        record = PixelFeatureRecord(
            image_id="test",
            site_id="test",
            original_timestamp=datetime(2024, 6, 21, 20, 30, tzinfo=ZoneInfo("UTC")),
            original_filename="test.jpg",
            local_path="/path/test.jpg",
            warm_pixel_proportion=1.0,
            warm_saturation_mean=255,
            horizon_warm_proportion=1.0,
            horizontal_hue_gradient=10.0,
            horizon_brightness_mean=200,
            upper_brightness_mean=100,
            hue_entropy=5.0,
            clipped_pixel_proportion=0.0,
        )
        score = compute_pixel_score(record)
        assert 0.0 <= score <= 1.0

    def test_high_warm_colors_increases_score(self):
        """Test that high warm color proportion increases score."""
        base_record = PixelFeatureRecord(
            image_id="test",
            site_id="test",
            original_timestamp=datetime(2024, 6, 21, 20, 30, tzinfo=ZoneInfo("UTC")),
            original_filename="test.jpg",
            local_path="/path/test.jpg",
        )

        # Low warm colors
        record_low = PixelFeatureRecord(
            **{**base_record.to_dict(), 'warm_pixel_proportion': 0.0}
        )
        score_low = compute_pixel_score(record_low)

        # High warm colors
        record_high = PixelFeatureRecord(
            **{**base_record.to_dict(), 'warm_pixel_proportion': 1.0}
        )
        score_high = compute_pixel_score(record_high)

        assert score_high > score_low

    def test_clipped_pixels_decreases_score(self):
        """Test that clipped highlights decrease score."""
        base_record = PixelFeatureRecord(
            image_id="test",
            site_id="test",
            original_timestamp=datetime(2024, 6, 21, 20, 30, tzinfo=ZoneInfo("UTC")),
            original_filename="test.jpg",
            local_path="/path/test.jpg",
            warm_pixel_proportion=0.5,
        )

        record_no_clip = PixelFeatureRecord(
            **{**base_record.to_dict(), 'clipped_pixel_proportion': 0.0}
        )
        record_clip = PixelFeatureRecord(
            **{**base_record.to_dict(), 'clipped_pixel_proportion': 0.5}
        )

        score_no_clip = compute_pixel_score(record_no_clip)
        score_clip = compute_pixel_score(record_clip)

        assert score_clip < score_no_clip

    def test_sunset_like_image_high_score(self):
        """Test that sunset-like features produce high score."""
        record = PixelFeatureRecord(
            image_id="test",
            site_id="test",
            original_timestamp=datetime(2024, 6, 21, 20, 30, tzinfo=ZoneInfo("UTC")),
            original_filename="test.jpg",
            local_path="/path/test.jpg",
            warm_pixel_proportion=0.3,
            warm_saturation_mean=200,
            horizon_warm_proportion=0.5,
            horizontal_hue_gradient=0.5,
            horizon_brightness_mean=180,
            upper_brightness_mean=100,
            hue_entropy=3.0,
            clipped_pixel_proportion=0.01,
        )
        score = compute_pixel_score(record)
        assert score > 0.5  # Should be a decent sunset score

    def test_poor_sunset_low_score(self):
        """Test that poor sunset features produce low score."""
        record = PixelFeatureRecord(
            image_id="test",
            site_id="test",
            original_timestamp=datetime(2024, 6, 21, 20, 30, tzinfo=ZoneInfo("UTC")),
            original_filename="test.jpg",
            local_path="/path/test.jpg",
            warm_pixel_proportion=0.01,
            warm_saturation_mean=50,
            horizon_warm_proportion=0.01,
            horizontal_hue_gradient=0.0,
            horizon_brightness_mean=100,
            upper_brightness_mean=100,
            hue_entropy=1.0,
            clipped_pixel_proportion=0.5,
        )
        score = compute_pixel_score(record)
        assert score < 0.3  # Should be a poor sunset score


class TestExtractFeaturesBatch:
    """Tests for extract_features_batch function."""

    def test_batch_extraction(self, tmp_path):
        """Test batch feature extraction."""
        from sunset.pixel_features import extract_features_batch

        # Create test images
        img1 = np.zeros((100, 100, 3), dtype=np.uint8)
        img1[:, :] = (100, 150, 200)
        path1 = tmp_path / "img1.jpg"
        cv2.imwrite(str(path1), img1)

        img2 = np.zeros((100, 100, 3), dtype=np.uint8)
        img2[:, :] = (200, 100, 50)
        path2 = tmp_path / "img2.jpg"
        cv2.imwrite(str(path2), img2)

        records = [
            {
                'image_id': 'img_001',
                'site_id': 'test',
                'local_path': str(path1),
                'original_timestamp': datetime(2024, 6, 21, 20, 30, tzinfo=ZoneInfo("UTC")),
                'original_filename': 'img1.jpg',
            },
            {
                'image_id': 'img_002',
                'site_id': 'test',
                'local_path': str(path2),
                'original_timestamp': datetime(2024, 6, 21, 20, 31, tzinfo=ZoneInfo("UTC")),
                'original_filename': 'img2.jpg',
            },
        ]

        cache_path = tmp_path / "pixel_features.parquet"
        df = extract_features_batch(records, cache_path=cache_path)

        assert len(df) == 2
        assert 'image_id' in df.columns
        assert 'warm_pixel_proportion' in df.columns
        assert cache_path.exists()

    def test_batch_resume_from_cache(self, tmp_path):
        """Test batch extraction resumes from cache."""
        from sunset.pixel_features import extract_features_batch

        img = np.zeros((100, 100, 3), dtype=np.uint8)
        img[:, :] = (100, 150, 200)
        path = tmp_path / "img.jpg"
        cv2.imwrite(str(path), img)

        records = [
            {
                'image_id': 'img_001',
                'site_id': 'test',
                'local_path': str(path),
                'original_timestamp': datetime(2024, 6, 21, 20, 30, tzinfo=ZoneInfo("UTC")),
                'original_filename': 'img.jpg',
            },
        ]

        cache_path = tmp_path / "pixel_features.parquet"

        # First run
        df1 = extract_features_batch(records, cache_path=cache_path)
        assert len(df1) == 1

        # Second run should use cache
        df2 = extract_features_batch(records, cache_path=cache_path)
        assert len(df2) == 1
        assert df2.iloc[0]['image_id'] == 'img_001'


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
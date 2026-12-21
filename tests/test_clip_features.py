"""Tests for CLIP embedding features in src/sunset/clip_features.py."""

import pytest
import numpy as np
import pandas as pd
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from sunset.clip_features import (
    CLIPFeatureRecord,
    CLIPEncoder,
    compute_sha256,
    load_image_pil,
    apply_sky_mask_to_pil,
    extract_clip_features,
    compute_clip_similarity,
    find_similar_sunsets,
)


class TestCLIPFeatureRecord:
    """Tests for CLIPFeatureRecord dataclass."""

    def test_default_creation(self):
        """Test creating a record with defaults."""
        record = CLIPFeatureRecord(
            image_id="test_001",
            site_id="test",
            original_timestamp=datetime(2024, 6, 21, 20, 30, tzinfo=ZoneInfo("UTC")),
            original_filename="test.jpg",
            local_path="/path/test.jpg",
        )
        assert record.image_id == "test_001"
        assert record.site_id == "test"
        assert record.embedding == []
        assert record.model_name == ""
        assert record.sha256 == ""

    def test_with_embedding(self):
        """Test creating a record with embedding."""
        emb = [0.1] * 512
        record = CLIPFeatureRecord(
            image_id="test_001",
            site_id="test",
            original_timestamp=datetime(2024, 6, 21, 20, 30, tzinfo=ZoneInfo("UTC")),
            original_filename="test.jpg",
            local_path="/path/test.jpg",
            embedding=emb,
            model_name="ViT-B-32",
            model_version="openai",
        )
        assert len(record.embedding) == 512
        assert record.model_name == "ViT-B-32"

    def test_to_dict(self):
        """Test conversion to dictionary."""
        record = CLIPFeatureRecord(
            image_id="test_001",
            site_id="test",
            original_timestamp=datetime(2024, 6, 21, 20, 30, tzinfo=ZoneInfo("UTC")),
            original_filename="test.jpg",
            local_path="/path/test.jpg",
            embedding=[0.1, 0.2, 0.3],
        )
        d = record.to_dict()
        assert d['image_id'] == "test_001"
        assert d['embedding'] == [0.1, 0.2, 0.3]

    def test_from_dict(self):
        """Test creation from dictionary."""
        d = {
            'image_id': 'test_001',
            'site_id': 'test',
            'original_timestamp': datetime(2024, 6, 21, 20, 30, tzinfo=ZoneInfo("UTC")),
            'original_filename': 'test.jpg',
            'local_path': '/path/test.jpg',
            'embedding': [0.1, 0.2, 0.3],
            'model_name': 'ViT-B-32',
        }
        record = CLIPFeatureRecord.from_dict(d)
        assert record.image_id == "test_001"
        assert record.embedding == [0.1, 0.2, 0.3]
        assert record.model_name == "ViT-B-32"


class TestSHA256:
    """Tests for SHA256 computation."""

    def test_compute_sha256(self, tmp_path):
        """Test SHA256 computation on a file."""
        test_file = tmp_path / "test.jpg"
        test_file.write_bytes(b"test content")

        sha = compute_sha256(test_file)
        assert len(sha) == 64
        assert all(c in '0123456789abcdef' for c in sha)


class TestImageLoading:
    """Tests for image loading with PIL."""

    def test_load_valid_image(self, tmp_path):
        """Test loading a valid image."""
        from PIL import Image
        img = Image.new('RGB', (100, 100), color='red')
        test_file = tmp_path / "test.jpg"
        img.save(test_file)

        pil_img = load_image_pil(test_file)
        assert pil_img is not None
        assert pil_img.size == (100, 100)
        assert pil_img.mode == 'RGB'

    def test_load_nonexistent_image(self):
        """Test loading a nonexistent image."""
        pil_img = load_image_pil(Path("/nonexistent/path.jpg"))
        assert pil_img is None


class TestApplyMask:
    """Tests for apply_sky_mask_to_pil."""

    def test_apply_mask(self, tmp_path):
        """Test applying sky mask to image."""
        from PIL import Image
        img = Image.new('RGB', (100, 100), color='red')
        mask = np.zeros((100, 100), dtype=bool)
        mask[25:75, 25:75] = True  # Center square

        masked = apply_sky_mask_to_pil(img, mask)

        # Check center is red, corners are black
        assert masked.getpixel((50, 50)) == (255, 0, 0)
        assert masked.getpixel((10, 10)) == (0, 0, 0)

    def test_apply_mask_resize(self, tmp_path):
        """Test applying mask with different size."""
        from PIL import Image
        img = Image.new('RGB', (200, 200), color='blue')
        mask = np.zeros((100, 100), dtype=bool)
        mask[25:75, 25:75] = True

        masked = apply_sky_mask_to_pil(img, mask)

        # Mask should be resized to match image
        assert masked.size == (200, 200)
        # Center should be blue (after resize, center area)
        assert masked.getpixel((100, 100)) == (0, 0, 255)


class TestCLIPEncoder:
    """Tests for CLIPEncoder class."""

    def test_encoder_creation_mock(self):
        """Test encoder creation with mock (no open_clip_torch)."""
        # This will use mock since open_clip_torch is not installed in test env
        encoder = CLIPEncoder(model_name="ViT-B-32", pretrained="openai", device="cpu")
        # Should not crash even without open_clip_torch
        assert encoder.model_name == "ViT-B-32"
        assert encoder.pretrained == "openai"
        assert encoder.device == "cpu"

    def test_encode_image_mock(self):
        """Test encoding with mock encoder."""
        encoder = CLIPEncoder.get_instance()
        from PIL import Image
        img = Image.new('RGB', (224, 224), color='red')

        embedding = encoder.encode_image(img)
        assert embedding is not None
        assert len(embedding) == 512  # Default mock dimension
        assert embedding.dtype == np.float32

    def test_encode_batch_mock(self):
        """Test batch encoding with mock encoder."""
        encoder = CLIPEncoder.get_instance()
        from PIL import Image
        images = [Image.new('RGB', (224, 224), color=c) for c in ['red', 'green', 'blue']]

        embeddings = encoder.encode_images_batch(images)
        assert embeddings.shape == (3, 512)
        assert embeddings.dtype == np.float32

    def test_singleton_pattern(self):
        """Test singleton instance returns same object."""
        encoder1 = CLIPEncoder.get_instance()
        encoder2 = CLIPEncoder.get_instance()
        assert encoder1 is encoder2

    def test_embedding_dimension(self):
        """Test getting embedding dimension."""
        encoder = CLIPEncoder.get_instance()
        dim = encoder.get_embedding_dim()
        assert dim == 512  # Default mock dimension


class TestExtractCLIPFeatures:
    """Tests for extract_clip_features function."""

    def test_extract_features_no_model(self, tmp_path):
        """Test feature extraction without model (uses mock)."""
        from PIL import Image
        img = Image.new('RGB', (100, 100), color='orange')
        test_file = tmp_path / "test.jpg"
        img.save(test_file)

        mask = np.ones((100, 100), dtype=bool)

        rec = extract_clip_features(
            image_path=test_file,
            site_id="test",
            image_id="test_001",
            original_timestamp=datetime(2024, 6, 21, 20, 30, tzinfo=ZoneInfo("America/Denver")),
            original_filename="test.jpg",
            mask_array=mask,
        )

        assert rec.image_id == "test_001"
        assert len(rec.embedding) == 512
        assert rec.model_name == "ViT-B-32"
        assert not rec.image_corrupted
        assert not rec.insufficient_sky_pixels
        assert rec.sha256 != ""

    def test_extract_features_with_mask(self, tmp_path):
        """Test feature extraction with sky mask."""
        from PIL import Image
        img = Image.new('RGB', (100, 100), color='orange')
        test_file = tmp_path / "test.jpg"
        img.save(test_file)

        # Only center is sky
        mask = np.zeros((100, 100), dtype=bool)
        mask[25:75, 25:75] = True

        rec = extract_clip_features(
            image_path=test_file,
            site_id="test",
            image_id="test_002",
            original_timestamp=datetime(2024, 6, 21, 20, 30, tzinfo=ZoneInfo("America/Denver")),
            original_filename="test.jpg",
            mask_array=mask,
        )

        assert len(rec.embedding) == 512

    def test_extract_features_insufficient_sky(self, tmp_path):
        """Test feature extraction with insufficient sky pixels."""
        from PIL import Image
        img = Image.new('RGB', (100, 100), color='orange')
        test_file = tmp_path / "test.jpg"
        img.save(test_file)

        # Only 10 pixels are sky
        mask = np.zeros((100, 100), dtype=bool)
        mask[0, 0] = True

        rec = extract_clip_features(
            image_path=test_file,
            site_id="test",
            image_id="test_003",
            original_timestamp=datetime(2024, 6, 21, 20, 30, tzinfo=ZoneInfo("America/Denver")),
            original_filename="test.jpg",
            mask_array=mask,
        )

        assert rec.insufficient_sky_pixels
        assert len(rec.embedding) == 0

    def test_extract_features_corrupted_image(self, tmp_path):
        """Test feature extraction handles corrupted image."""
        test_file = tmp_path / "corrupt.jpg"
        test_file.write_bytes(b"not an image")

        rec = extract_clip_features(
            image_path=test_file,
            site_id="test",
            image_id="test_004",
            original_timestamp=datetime(2024, 6, 21, 20, 30, tzinfo=ZoneInfo("America/Denver")),
            original_filename="corrupt.jpg",
        )

        assert rec.image_corrupted
        assert len(rec.embedding) == 0


class TestCLIPSimilarity:
    """Tests for CLIP similarity computation."""

    def test_similarity_identical(self):
        """Test similarity of identical embeddings."""
        emb = np.random.randn(512).astype(np.float32)
        emb = emb / np.linalg.norm(emb)
        emb_list = emb.tolist()

        sim = compute_clip_similarity(emb_list, emb_list)
        assert abs(sim - 1.0) < 1e-6

    def test_similarity_orthogonal(self):
        """Test similarity of orthogonal embeddings."""
        emb1 = np.zeros(512, dtype=np.float32)
        emb1[0] = 1.0
        emb2 = np.zeros(512, dtype=np.float32)
        emb2[1] = 1.0

        sim = compute_clip_similarity(emb1.tolist(), emb2.tolist())
        assert abs(sim - 0.0) < 1e-6

    def test_similarity_opposite(self):
        """Test similarity of opposite embeddings."""
        emb = np.random.randn(512).astype(np.float32)
        emb = emb / np.linalg.norm(emb)

        sim = compute_clip_similarity(emb.tolist(), (-emb).tolist())
        assert abs(sim - (-1.0)) < 1e-6


class TestFindSimilarSunsets:
    """Tests for find_similar_sunsets function."""

    def test_find_similar(self):
        """Test finding similar embeddings."""
        # Create reference embeddings
        ref_embs = []
        for i in range(10):
            emb = np.random.randn(512).astype(np.float32)
            emb = emb / np.linalg.norm(emb)
            ref_embs.append(emb.tolist())

        df = pd.DataFrame({
            'image_id': [f'img_{i:03d}' for i in range(10)],
            'embedding': ref_embs,
        })

        # Query with first embedding (should match itself best)
        query_emb = ref_embs[0]
        results = find_similar_sunsets(query_emb, df, top_k=3)

        assert len(results) == 3
        assert results.iloc[0]['image_id'] == 'img_000'
        assert results.iloc[0]['similarity'] > 0.99

    def test_find_similar_empty(self):
        """Test finding similar with empty dataframe."""
        df = pd.DataFrame({'image_id': [], 'embedding': []})
        query_emb = np.random.randn(512).astype(np.float32).tolist()

        results = find_similar_sunsets(query_emb, df, top_k=3)
        assert len(results) == 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
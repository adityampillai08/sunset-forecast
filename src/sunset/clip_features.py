"""CLIP embedding features for sunset quality prediction.

This module extracts CLIP image embeddings from sky-masked images to capture
high-level visual semantics that correlate with sunset quality.

EXPERIMENTAL: the mock fallback exists only for unit tests and no real CLIP
model has been run.
"""

from __future__ import annotations

import logging
import hashlib
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Optional, List

import numpy as np
import pandas as pd
from PIL import Image

logger = logging.getLogger(__name__)


@dataclass
class CLIPFeatureRecord:
    """Container for CLIP embedding features of a single image."""
    image_id: str
    site_id: str
    original_timestamp: datetime
    original_filename: str
    local_path: str

    # CLIP embedding (512-dim for ViT-B/32, 768 for ViT-L/14, etc.)
    embedding: List[float] = None

    # Model info
    model_name: str = ""
    model_version: str = ""

    # Quality flags
    mask_missing: bool = False
    image_corrupted: bool = False
    insufficient_sky_pixels: bool = False
    sha256: str = ""

    def __post_init__(self):
        if self.embedding is None:
            self.embedding = []

    def to_dict(self) -> dict:
        d = {k: v for k, v in self.__dict__.items() if k != 'embedding'}
        if self.embedding:
            d['embedding'] = self.embedding
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "CLIPFeatureRecord":
        return cls(**d)


def compute_sha256(image_path: Path) -> str:
    """Compute SHA256 hash of image file."""
    sha256_hash = hashlib.sha256()
    with open(image_path, 'rb') as f:
        for chunk in iter(lambda: f.read(8192), b''):
            sha256_hash.update(chunk)
    return sha256_hash.hexdigest()


def load_image_pil(image_path: Path) -> Optional[Image.Image]:
    """Load image as PIL Image."""
    try:
        return Image.open(image_path).convert('RGB')
    except Exception as e:
        logger.warning(f"Failed to load image {image_path}: {e}")
        return None


class CLIPEncoder:
    """Wrapper for OpenCLIP model to extract image embeddings."""

    _instance: Optional["CLIPEncoder"] = None

    def __init__(
        self,
        model_name: str = "ViT-B-32",
        pretrained: str = "openai",
        device: str = "cpu",
    ):
        self.model_name = model_name
        self.pretrained = pretrained
        self.device = device
        self.model = None
        self.preprocess = None
        self.tokenizer = None
        self._load_model()

    def _load_model(self):
        """Load the CLIP model using open_clip_torch."""
        try:
            import open_clip
            import torch

            self.model, _, self.preprocess = open_clip.create_model_and_transforms(
                self.model_name,
                pretrained=self.pretrained,
                device=self.device,
            )
            self.tokenizer = open_clip.get_tokenizer(self.model_name)
            self.model.eval()
            logger.info(f"Loaded CLIP model: {self.model_name} ({self.pretrained}) on {self.device}")
        except ImportError:
            logger.warning("open_clip_torch not installed. CLIP features will use mock embeddings.")
            self.model = None
        except Exception as e:
            logger.error(f"Failed to load CLIP model: {e}")
            self.model = None

    @classmethod
    def get_instance(cls, **kwargs) -> "CLIPEncoder":
        """Get singleton instance."""
        if cls._instance is None:
            cls._instance = cls(**kwargs)
        return cls._instance

    def encode_image(self, image: Image.Image) -> Optional[np.ndarray]:
        """Encode a single PIL image to embedding vector."""
        if self.model is None:
            # Return mock embedding for testing
            return np.random.randn(512).astype(np.float32)

        import torch

        with torch.no_grad():
            image_tensor = self.preprocess(image).unsqueeze(0).to(self.device)
            embedding = self.model.encode_image(image_tensor)
            embedding = embedding / embedding.norm(dim=-1, keepdim=True)
            return embedding.cpu().numpy().flatten().astype(np.float32)

    def encode_images_batch(self, images: List[Image.Image]) -> np.ndarray:
        """Encode a batch of PIL images to embedding matrix."""
        if self.model is None:
            # Return mock embeddings for testing
            return np.random.randn(len(images), 512).astype(np.float32)

        import torch

        with torch.no_grad():
            image_tensors = torch.stack([
                self.preprocess(img) for img in images
            ]).to(self.device)
            embeddings = self.model.encode_image(image_tensors)
            embeddings = embeddings / embeddings.norm(dim=-1, keepdim=True)
            return embeddings.cpu().numpy().astype(np.float32)

    def get_embedding_dim(self) -> int:
        """Get the embedding dimension."""
        if self.model is None:
            return 512  # Default for ViT-B/32
        import torch
        with torch.no_grad():
            dummy = torch.randn(1, 3, 224, 224).to(self.device)
            emb = self.model.encode_image(dummy)
            return emb.shape[-1]


def apply_sky_mask_to_pil(image: Image.Image, mask_array: np.ndarray) -> Image.Image:
    """Apply sky mask to PIL image, setting non-sky pixels to black."""
    img_array = np.array(image)
    h, w = img_array.shape[:2]

    if mask_array.shape != (h, w):
        import cv2
        mask_array = cv2.resize(
            mask_array.astype(np.uint8), (w, h),
            interpolation=cv2.INTER_NEAREST
        ).astype(bool)

    # Apply mask: keep sky pixels, zero out others
    masked = img_array.copy()
    masked[~mask_array] = 0

    return Image.fromarray(masked)


def extract_clip_features(
    image_path: Path,
    site_id: str,
    image_id: str,
    original_timestamp: datetime,
    original_filename: str,
    mask_array: Optional[np.ndarray] = None,
    encoder: Optional[CLIPEncoder] = None,
) -> CLIPFeatureRecord:
    """Extract CLIP embedding features from a single image.

    Args:
        image_path: Path to image file
        site_id: Site identifier
        image_id: Unique image identifier
        original_timestamp: Image timestamp (timezone-aware)
        original_filename: Original filename
        mask_array: Optional boolean sky mask (H, W)
        encoder: CLIPEncoder instance (created if not provided)

    Returns:
        CLIPFeatureRecord with embedding and metadata
    """
    record = CLIPFeatureRecord(
        image_id=image_id,
        site_id=site_id,
        original_timestamp=original_timestamp,
        original_filename=original_filename,
        local_path=str(image_path),
    )

    # Compute SHA256
    try:
        record.sha256 = compute_sha256(image_path)
    except Exception as e:
        logger.warning(f"SHA256 computation failed for {image_path}: {e}")

    # Load image
    pil_image = load_image_pil(image_path)
    if pil_image is None:
        record.image_corrupted = True
        return record

    # Apply sky mask if provided
    if mask_array is not None:
        if mask_array.sum() < 100:
            record.insufficient_sky_pixels = True
            logger.warning(f"Insufficient sky pixels for {image_id}")
            return record
        pil_image = apply_sky_mask_to_pil(pil_image, mask_array)

    # Get encoder
    if encoder is None:
        encoder = CLIPEncoder.get_instance()

    # Extract embedding
    try:
        embedding = encoder.encode_image(pil_image)
        if embedding is not None:
            record.embedding = embedding.tolist()
            record.model_name = encoder.model_name
            record.model_version = encoder.pretrained
    except Exception as e:
        logger.error(f"CLIP encoding failed for {image_id}: {e}")

    return record


def extract_clip_features_batch(
    image_records: list[dict],
    mask_dir: Optional[Path] = None,
    cache_path: Optional[Path] = None,
    encoder: Optional[CLIPEncoder] = None,
    batch_size: int = 32,
) -> pd.DataFrame:
    """Extract CLIP features for a batch of images.

    Args:
        image_records: List of dicts with keys: image_id, site_id, local_path,
                       original_timestamp, original_filename
        mask_dir: Directory containing sky masks (numpy arrays)
        cache_path: Optional path to cache features incrementally
        encoder: CLIPEncoder instance (created if not provided)
        batch_size: Batch size for encoding

    Returns:
        DataFrame with one row per image
    """
    records = []
    cache_df = None

    if cache_path and cache_path.exists():
        try:
            cache_df = pd.read_parquet(cache_path)
            logger.info(f"Loaded CLIP cache with {len(cache_df)} existing features")
        except Exception as e:
            logger.warning(f"Failed to load CLIP cache: {e}")

    processed_ids = set(cache_df['image_id'].tolist()) if cache_df is not None else set()

    # Get encoder
    if encoder is None:
        encoder = CLIPEncoder.get_instance()

    # Collect images for batch processing
    pending_records = []
    for rec_dict in image_records:
        image_id = rec_dict['image_id']
        if image_id in processed_ids:
            logger.debug(f"Skipping cached image: {image_id}")
            continue

        image_path = Path(rec_dict['local_path'])
        if not image_path.exists():
            logger.warning(f"Image not found: {image_path}")
            continue

        # Load mask if available
        mask_array = None
        if mask_dir:
            from sunset.masks import load_mask
            mask_obj = load_mask(rec_dict['site_id'], mask_dir)
            if mask_obj:
                mask_array = mask_obj.load_mask()

        pending_records.append((rec_dict, mask_array))

    # Process in batches
    for i in range(0, len(pending_records), batch_size):
        batch = pending_records[i:i + batch_size]

        # Load and mask images
        pil_images = []
        valid_indices = []
        for idx, (rec_dict, mask_array) in enumerate(batch):
            pil_image = load_image_pil(Path(rec_dict['local_path']))
            if pil_image is None:
                # Create empty record for corrupted image
                rec = CLIPFeatureRecord(
                    image_id=rec_dict['image_id'],
                    site_id=rec_dict['site_id'],
                    original_timestamp=rec_dict['original_timestamp'],
                    original_filename=rec_dict['original_filename'],
                    local_path=rec_dict['local_path'],
                    image_corrupted=True,
                )
                records.append(rec.to_dict())
                continue

            if mask_array is not None:
                if mask_array.sum() < 100:
                    rec = CLIPFeatureRecord(
                        image_id=rec_dict['image_id'],
                        site_id=rec_dict['site_id'],
                        original_timestamp=rec_dict['original_timestamp'],
                        original_filename=rec_dict['original_filename'],
                        local_path=rec_dict['local_path'],
                        insufficient_sky_pixels=True,
                    )
                    records.append(rec.to_dict())
                    continue
                pil_image = apply_sky_mask_to_pil(pil_image, mask_array)

            pil_images.append(pil_image)
            valid_indices.append(idx)

        # Batch encode
        if pil_images:
            try:
                embeddings = encoder.encode_images_batch(pil_images)
                for j, embed in enumerate(embeddings):
                    idx = valid_indices[j]
                    rec_dict, _ = batch[idx]
                    rec = CLIPFeatureRecord(
                        image_id=rec_dict['image_id'],
                        site_id=rec_dict['site_id'],
                        original_timestamp=rec_dict['original_timestamp'],
                        original_filename=rec_dict['original_filename'],
                        local_path=rec_dict['local_path'],
                        embedding=embed.tolist(),
                        model_name=encoder.model_name,
                        model_version=encoder.pretrained,
                    )
                    try:
                        rec.sha256 = compute_sha256(Path(rec_dict['local_path']))
                    except Exception:
                        pass
                    records.append(rec.to_dict())
            except Exception as e:
                logger.error(f"Batch encoding failed: {e}")
                for j in valid_indices:
                    rec_dict, _ = batch[j]
                    rec = CLIPFeatureRecord(
                        image_id=rec_dict['image_id'],
                        site_id=rec_dict['site_id'],
                        original_timestamp=rec_dict['original_timestamp'],
                        original_filename=rec_dict['original_filename'],
                        local_path=rec_dict['local_path'],
                        image_corrupted=True,
                    )
                    records.append(rec.to_dict())

        # Incremental cache save
        if len(records) % 10 == 0 and cache_path:
            temp_df = pd.DataFrame(records)
            if cache_df is not None:
                temp_df = pd.concat([cache_df, temp_df], ignore_index=True)
            temp_df.to_parquet(cache_path, index=False)

    # Final save
    if records:
        new_df = pd.DataFrame(records)
        if cache_df is not None:
            new_df = pd.concat([cache_df, new_df], ignore_index=True)
        if cache_path:
            new_df.to_parquet(cache_path, index=False)
        return new_df
    elif cache_df is not None:
        return cache_df
    else:
        return pd.DataFrame()


def compute_clip_similarity(
    embedding1: List[float],
    embedding2: List[float],
) -> float:
    """Compute cosine similarity between two CLIP embeddings."""
    v1 = np.array(embedding1, dtype=np.float32)
    v2 = np.array(embedding2, dtype=np.float32)
    return float(np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-8))


def find_similar_sunsets(
    query_embedding: List[float],
    reference_embeddings: pd.DataFrame,
    top_k: int = 5,
) -> pd.DataFrame:
    """Find most similar sunset images by CLIP embedding similarity.

    Args:
        query_embedding: Query embedding vector
        reference_embeddings: DataFrame with 'embedding' column (list of floats)
        top_k: Number of top matches to return

    Returns:
        DataFrame with top_k rows sorted by similarity (descending)
    """
    query = np.array(query_embedding, dtype=np.float32)
    query_norm = np.linalg.norm(query)

    similarities = []
    for _, row in reference_embeddings.iterrows():
        emb = np.array(row['embedding'], dtype=np.float32)
        sim = float(np.dot(query, emb) / (query_norm * np.linalg.norm(emb) + 1e-8))
        similarities.append(sim)

    reference_embeddings = reference_embeddings.copy()
    reference_embeddings['similarity'] = similarities
    return reference_embeddings.nlargest(top_k, 'similarity')


if __name__ == "__main__":
    import logging
    logging.basicConfig(level=logging.INFO)

    # Test with synthetic image
    test_img = Path("data/test_images/valid.jpg")
    if test_img.exists():
        from sunset.masks import SkyMask
        from datetime import datetime
        from zoneinfo import ZoneInfo

        mask = SkyMask(
            site_id="test",
            mask_path=Path("data/masks/test_sky_mask.png"),
            image_width=300,
            image_height=200,
        )
        mask_array = mask.load_mask()

        rec = extract_clip_features(
            image_path=test_img,
            site_id="test",
            image_id="test_001",
            original_timestamp=datetime(2024, 6, 21, 20, 30, tzinfo=ZoneInfo("America/Denver")),
            original_filename="test.jpg",
            mask_array=mask_array,
        )

        print(f"Image: {rec.image_id}")
        print(f"Embedding dim: {len(rec.embedding) if rec.embedding else 0}")
        print(f"Model: {rec.model_name} ({rec.model_version})")
        print(f"SHA256: {rec.sha256[:16]}...")